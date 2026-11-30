"""Retrieval: find the requirements most relevant to a question.

Two strategies, combined:

1. Exact ID lookup. If the question names a requirement ("03.05.03" or
   "3.5.3"), it is normalized to the index's revision and returned first.
2. BM25 keyword ranking over every requirement's text.

Why BM25 and not embeddings? The corpus is ~100 requirements written in
consistent NIST vocabulary, and people searching it usually use that same
vocabulary ("multi-factor", "audit", "media sanitization"). BM25 is fast,
needs no model download, runs fully offline, and every score can be
explained by hand. An embedding retriever can be added later behind the
same `search()` interface.

BM25 reference: Robertson & Zaragoza, "The Probabilistic Relevance
Framework: BM25 and Beyond" (2009). Defaults k1=1.5, b=0.75 are the
commonly used values.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .catalog import Requirement

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Very common words that carry no meaning for search.
_STOPWORDS = frozenset(
    """a an and are as at be by for from has have how i in is it its of on or
    that the this to was what when which who will with do does should must
    can my our we you your""".split()
)

# Matches "03.05.03", "3.05.03", "3.5.3" (but not inside longer numbers).
_ID_RE = re.compile(r"(?<![\d.])0?3\.(\d{1,2})\.(\d{1,2})(?![\d.]*\d)")


# Acronyms and plain-English words people use vs. the words NIST uses.
# Applied to queries only, so the source text is never altered.
_SYNONYMS = {
    # Rev 3 writes "multi-factor", Rev 2 writes "multifactor"; cover both.
    "mfa": "multi factor multifactor authentication",
    "2fa": "multi factor multifactor authentication",
    "cui": "controlled unclassified information",
    "fips": "fips cryptographic",
    "vpn": "remote access",
    "logs": "audit logging",
    "log": "audit logging",
    "keep": "retain",
    "retention": "retain",
    "patch": "flaw remediation",
    "patching": "flaw remediation",
    "wipe": "sanitize",
    "password": "password authenticator",
    "passwords": "password authenticator",
    "training": "training awareness",
    "backup": "backup",
    "encrypt": "cryptographic encrypt",
    "encryption": "cryptographic encrypt",
    "ir": "incident response",
    "poam": "plan action milestones",
    "poa": "plan action milestones",  # "POA&M" tokenizes to "poa" + "m"
    "ssp": "system security plan",
}


def _stem(t: str) -> str:
    """A deliberately tiny stemmer: logging/logged/logs -> log.

    Not linguistically perfect (that's what Porter/Snowball are for), but
    predictable, dependency-free, and good enough for this vocabulary.
    """
    for suffix in ("ing", "ed", "es", "s"):
        if len(t) > len(suffix) + 3 and t.endswith(suffix):
            return t[: -len(suffix)]
    return t


def tokenize(text: str) -> list[str]:
    lowered = text.lower()
    tokens = _TOKEN_RE.findall(lowered)
    # "multi-factor" -> ["multi", "factor"]; also add the joined form so
    # "multifactor" and "multi-factor" match each other.
    joined = re.findall(r"[a-z]+(?:-[a-z]+)+", lowered)
    tokens += [j.replace("-", "") for j in joined]
    return [_stem(t) for t in tokens if t not in _STOPWORDS]


def tokenize_query(query: str) -> list[str]:
    """Tokenize a user question: drop requirement IDs, expand synonyms."""
    query = _ID_RE.sub(" ", query)
    words = []
    for w in _TOKEN_RE.findall(query.lower()):
        words.append(w)
        if w in _SYNONYMS:
            words.append(_SYNONYMS[w])
    return tokenize(" ".join(words))


def format_id(family: int, req: int, rev: str) -> str:
    """Rev 3 IDs look like 03.05.03; Rev 2 IDs look like 3.5.3."""
    return f"03.{family:02d}.{req:02d}" if rev == "3" else f"3.{family}.{req}"


def extract_ids(query: str, rev: str = "3") -> list[str]:
    """Normalize any requirement numbers in the query to the given revision's format."""
    return [format_id(int(f), int(r), rev) for f, r in _ID_RE.findall(query)]


@dataclass
class Hit:
    requirement: Requirement
    score: float
    reason: str  # "id match" or "keyword"


class Index:
    """A tiny in-memory BM25 index. Builds in milliseconds for this corpus."""

    def __init__(self, reqs: list[Requirement], k1: float = 1.5, b: float = 0.75):
        self.reqs = reqs
        self.rev = reqs[0].rev if reqs else "3"
        self.k1, self.b = k1, b
        self.by_id = {r.req_id: r for r in reqs}
        # Title and family are repeated to weight them above body text.
        self.docs = [
            tokenize(f"{r.title} {r.title} {r.family} {r.to_text()}") for r in reqs
        ]
        self.tfs = [Counter(d) for d in self.docs]
        self.avgdl = sum(len(d) for d in self.docs) / max(len(self.docs), 1)
        n = len(self.docs)
        df = Counter(t for d in self.docs for t in set(d))
        # BM25 IDF with +1 inside the log so scores stay positive.
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def bm25(self, query_tokens: list[str], i: int) -> float:
        tf, dl = self.tfs[i], len(self.docs[i])
        score = 0.0
        for t in query_tokens:
            if t not in tf:
                continue
            f = tf[t]
            denom = f + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
            score += self.idf.get(t, 0.0) * f * (self.k1 + 1) / denom
        return score

    def search(self, query: str, k: int = 5, include_withdrawn: bool = False) -> list[Hit]:
        hits: list[Hit] = []
        seen: set[str] = set()

        for rid in extract_ids(query, self.rev):
            if rid in self.by_id and rid not in seen:
                hits.append(Hit(self.by_id[rid], float("inf"), "id match"))
                seen.add(rid)

        q = tokenize_query(query)
        scored = []
        for i, r in enumerate(self.reqs):
            if r.req_id in seen or (r.withdrawn and not include_withdrawn):
                continue
            s = self.bm25(q, i)
            if s > 0:
                scored.append((s, r))
        scored.sort(key=lambda x: x[0], reverse=True)
        hits += [Hit(r, s, "keyword") for s, r in scored[: max(k - len(hits), 0)]]
        return hits[:k]
