"""The 'G' in RAG: hand retrieved requirements to the LLM and get a cited answer."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .llm import Backend
from .search import Hit, Index

_REV_INFO = {
    "2": ("Revision 2 (February 2020, includes updates as of January 28, 2021)",
          "3.5.3", r"(?<![\d.])(3\.\d{1,2}\.\d{1,2})(?![\d.]*\d)"),
    "3": ("Revision 3 (May 2024)", "03.05.03", r"(03\.\d{2}\.\d{2})"),
}

_SYSTEM_TEMPLATE = """You answer questions about NIST SP 800-171 {rev_name}, \
"Protecting Controlled Unclassified Information in Nonfederal Systems and Organizations."

Rules:
- Use ONLY the requirement excerpts provided. Do not use outside knowledge of the standard.
- Cite every claim with the requirement number in square brackets, like [{example}].
- Quote the exact requirement wording when it matters.
- If the excerpts do not answer the question, say so plainly and suggest which \
requirement family might, instead of guessing.
- Text like [Assignment: organization-defined time period] means NIST leaves the value \
to the organization. Say that; never invent a number.
- This is reference help, not an assessment. Do not state that an organization is or \
is not compliant.
"""


def system_prompt(rev: str = "3") -> str:
    name, example, _ = _REV_INFO[rev]
    return _SYSTEM_TEMPLATE.format(rev_name=name, example=example)


# Kept for callers that only use Rev 3.
SYSTEM_PROMPT = system_prompt("3")


@dataclass
class Answer:
    question: str
    text: str
    sources: list[Hit]
    backend: str
    rev: str = "3"

    @property
    def cited_ids(self) -> list[str]:
        pattern = _REV_INFO[self.rev][2]
        return sorted(set(re.findall(r"\[" + pattern + r"\]", self.text)))

    @property
    def uncited_sources(self) -> list[str]:
        """Citations the model made that weren't in what we gave it (a hallucination flag)."""
        given = {h.requirement.req_id for h in self.sources}
        return [c for c in self.cited_ids if c not in given]


def build_user_prompt(question: str, hits: list[Hit]) -> str:
    excerpts = "\n\n".join(
        f"<requirement id=\"{h.requirement.req_id}\">\n{h.requirement.to_text()}\n</requirement>"
        for h in hits
    )
    return f"Requirement excerpts:\n\n{excerpts}\n\nQuestion: {question}"


def ask(question: str, index: Index, backend: Backend, k: int = 5) -> Answer:
    hits = index.search(question, k=k)
    if not hits:
        return Answer(question, "No matching requirements found. Try different wording.",
                      [], backend.name, index.rev)
    text = backend.complete(system_prompt(index.rev), build_user_prompt(question, hits))
    return Answer(question, text, hits, backend.name, index.rev)
