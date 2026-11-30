"""Load NIST SP 800-171 requirements from NIST's official machine-readable sources.

Revision 3 (May 2024): NIST's OSCAL catalog
    https://github.com/usnistgov/oscal-content
    nist.gov/SP800-171/rev3/json/NIST_SP800-171_rev3_catalog.json

Revision 2 (Feb 2020, incl. Jan 2021 updates): NIST's security requirements CSV
    https://csrc.nist.gov/pubs/sp/800/171/r2/upd1/final  (Supplemental Material)
    Rev 2 is what CMMC Level 2 is built on (32 CFR 170), even though NIST has
    marked it superseded by Rev 3.

Design choice: one chunk per requirement. A requirement is the unit an
assessor talks about ("3.5.3", "03.05.03"), so it is also the unit we
retrieve and cite. Using NIST's structured data instead of the PDF means we
never split a requirement in half.

The two revisions use different ID formats, which keeps citations unambiguous:
    Rev 2: 3.5.3        Rev 3: 03.05.03
"""

from __future__ import annotations

import csv
import io
import json
import re
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path

REVISIONS = ("2", "3")

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

SOURCES = {
    "3": {
        "url": "https://raw.githubusercontent.com/usnistgov/oscal-content/main/"
               "nist.gov/SP800-171/rev3/json/NIST_SP800-171_rev3_catalog.json",
        "raw": DATA_DIR / "NIST_SP800-171_rev3_catalog.json",
    },
    "2": {
        "url": "https://csrc.nist.gov/files/pubs/sp/800/171/r2/upd1/final/docs/"
               "sp800-171r2-security-reqs.csv",
        "raw": DATA_DIR / "sp800-171r2-security-reqs.csv",
    },
}

# Kept for backward compatibility with earlier code/tests.
RAW_PATH = SOURCES["3"]["raw"]

# OSCAL marks organization-defined parameters inline like this:
#   {{ insert: param, A.03.01.01.ODP.01 }}
_PARAM_RE = re.compile(r"\{\{\s*insert:\s*param,\s*([^}\s]+)\s*\}\}")

# Rev 2 CSV statements carry footnote markers like "[24] [25]."
_FOOTNOTE_RE = re.compile(r"\s*(\[\d+\]\s*)+")


def chunks_path(rev: str) -> Path:
    return DATA_DIR / f"chunks_rev{rev}.jsonl"


@dataclass
class Requirement:
    """One SP 800-171 requirement, flattened into searchable text."""

    req_id: str  # "03.05.03" (Rev 3) or "3.5.3" (Rev 2)
    title: str  # "Multi-Factor Authentication" (Rev 2 has no titles)
    family: str  # "Identification and Authentication"
    statement: str  # the requirement text an organization must meet
    discussion: str = ""  # NIST's guidance ("Discussion" in the PDF)
    withdrawn: bool = False
    withdrawn_note: str = ""  # e.g. "Incorporated into 03.01.12."
    objectives: list[str] = field(default_factory=list)  # assessment objectives
    rev: str = "3"
    req_type: str = ""  # Rev 2 only: "Basic" or "Derived"

    @property
    def label(self) -> str:
        """Short human label: '03.05.03 Multi-Factor Authentication' or '3.5.3 (Basic)'."""
        if self.title:
            return f"{self.req_id} {self.title}"
        return f"{self.req_id} ({self.req_type})" if self.req_type else self.req_id

    def to_text(self) -> str:
        """The text that gets indexed and shown to the LLM."""
        lines = [f"SP 800-171 Rev {self.rev}, {self.label} (Family: {self.family})"]
        if self.withdrawn:
            lines.append(f"WITHDRAWN. {self.withdrawn_note}".strip())
            return "\n".join(lines)
        lines.append(f"Requirement:\n{self.statement}")
        if self.discussion:
            lines.append(f"Discussion:\n{self.discussion}")
        return "\n".join(lines)


def download(rev: str) -> Path:
    """Fetch the official source file for a revision."""
    src = SOURCES[rev]
    src["raw"].parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(src["url"], timeout=60) as resp:  # noqa: S310 (fixed https URL)
        src["raw"].write_bytes(resp.read())
    return src["raw"]


# Kept so older call sites keep working.
def download_catalog() -> Path:
    return download("3")


# ---------------------------------------------------------------- Rev 3 (OSCAL)

def _param_labels(control: dict) -> dict[str, str]:
    """Map parameter IDs to readable text, NIST style: [Assignment: ...]."""
    out = {}
    for p in control.get("params", []):
        usage = p.get("usage") or p.get("label") or "organization-defined value"
        out[p["id"]] = f"[Assignment: {usage}]"
    return out


def _fill_params(text: str, labels: dict[str, str]) -> str:
    return _PARAM_RE.sub(lambda m: labels.get(m.group(1), "[Assignment]"), text)


def _render_items(part: dict, labels: dict[str, str], depth: int = 0) -> list[str]:
    """Render the nested statement items (a., b., 1., 2., ...) as indented lines."""
    lines = []
    prose = part.get("prose", "").strip()
    if prose:
        label = _item_label(part.get("id", ""))
        prefix = f"{label} " if label else ""
        lines.append("  " * depth + prefix + _fill_params(prose, labels))
    for child in part.get("parts", []):
        lines.extend(_render_items(child, labels, depth + (1 if prose else 0)))
    return lines


def _item_label(part_id: str) -> str:
    """'SR-03.01.01.c.02' -> '2.'   'SR-03.01.01.c' -> 'c.'"""
    m = re.match(r"SR-\d+\.\d+\.\d+((?:\.\w+)*)$", part_id)
    if not m or not m.group(1):
        return ""
    last = m.group(1).split(".")[-1]
    return f"{int(last)}." if last.isdigit() else f"{last}."


def _prop(obj: dict, name: str) -> str | None:
    for p in obj.get("props", []):
        if p.get("name") == name:
            return p.get("value")
    return None


def _withdrawn_note(control: dict) -> str:
    notes = []
    for link in control.get("links", []):
        rel, target = link.get("rel", ""), link.get("href", "")
        if rel == "incorporated_into":
            notes.append(f"Incorporated into {target}.")
        elif rel == "addressed_by":
            notes.append(f"Addressed by {target}.")
    return " ".join(notes)


def parse_catalog(catalog_json: dict) -> list[Requirement]:
    """Turn the Rev 3 OSCAL catalog into a flat list of Requirements."""
    reqs: list[Requirement] = []
    for group in catalog_json["catalog"]["groups"]:
        family = group["title"]
        for control in group.get("controls", []):
            req_id = _prop(control, "sort-id") or control["id"].split("_")[-1]
            if _prop(control, "status") == "withdrawn":
                reqs.append(
                    Requirement(
                        req_id=req_id,
                        # NIST titles withdrawn entries with just the number.
                        title="(withdrawn)",
                        family=family,
                        statement="",
                        withdrawn=True,
                        withdrawn_note=_withdrawn_note(control),
                        rev="3",
                    )
                )
                continue

            labels = _param_labels(control)
            statement, discussion, objectives = [], "", []
            for part in control.get("parts", []):
                name = part.get("name")
                if name == "statement":
                    statement = _render_items(part, labels)
                elif name == "guidance":
                    discussion = _fill_params(part.get("prose", "").strip(), labels)
                elif name == "assessment-objective" and part.get("prose"):
                    objectives.append(_fill_params(part["prose"].strip(), labels))

            reqs.append(
                Requirement(
                    req_id=req_id,
                    title=control["title"],
                    family=family,
                    statement="\n".join(statement),
                    discussion=discussion,
                    objectives=objectives,
                    rev="3",
                )
            )
    return reqs


# ---------------------------------------------------------------- Rev 2 (CSV)

def _clean(s: str) -> str:
    return re.sub(r"[ \t]+", " ", (s or "")).strip()


def parse_rev2_csv(text: str) -> list[Requirement]:
    """Turn NIST's Rev 2 security requirements CSV into Requirements.

    Columns (from NIST's file): Family, Basic/Derived Security Requirement,
    Identifier, Sort-As, " Security Requirement" (leading space in the
    header), Discussion. Some discussions end with footnote text.
    """
    reader = csv.DictReader(io.StringIO(text))
    # Normalize header whitespace so " Security Requirement" works.
    reader.fieldnames = [f.strip() for f in reader.fieldnames or []]
    reqs = []
    for row in reader:
        rid = _clean(row.get("Identifier", ""))
        if not rid:
            continue
        family = _clean(row["Family"])
        # NIST's file has "Incident response"; every other family is title case.
        family = "Incident Response" if family.lower() == "incident response" else family
        statement = _FOOTNOTE_RE.sub(" ", row["Security Requirement"]).strip()
        # "accounts.[24] [25]." leaves "accounts. ." -> "accounts."
        statement = re.sub(r"\.(\s*\.)+\s*$", ".", statement)
        reqs.append(
            Requirement(
                req_id=rid,
                title="",
                family=family,
                statement=statement,
                discussion=row.get("Discussion", "").strip(),
                rev="2",
                req_type=_clean(row.get("Basic/Derived Security Requirement", "")),
            )
        )
    return reqs


# ---------------------------------------------------------------- storage

def parse(rev: str) -> list[Requirement]:
    raw = SOURCES[rev]["raw"]
    if rev == "3":
        return parse_catalog(json.loads(raw.read_text(encoding="utf-8")))
    return parse_rev2_csv(raw.read_text(encoding="utf-8-sig"))


def save_chunks(reqs: list[Requirement], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in reqs:
            f.write(json.dumps(asdict(r)) + "\n")
    return path


def load_chunks(rev: str = "3") -> list[Requirement]:
    path = chunks_path(rev)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python -m nist_rag ingest` first."
        )
    with path.open(encoding="utf-8") as f:
        return [Requirement(**json.loads(line)) for line in f if line.strip()]


def ingest(rev: str = "3", download_fresh: bool = True) -> list[Requirement]:
    """Download (optional), parse, and save chunks for one revision."""
    if download_fresh or not SOURCES[rev]["raw"].exists():
        download(rev)
    reqs = parse(rev)
    save_chunks(reqs, chunks_path(rev))
    return reqs
