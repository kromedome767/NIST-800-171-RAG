"""Load NIST SP 800-171 Rev 3 from NIST's official OSCAL catalog.

Source of truth: https://github.com/usnistgov/oscal-content
(nist.gov/SP800-171/rev3/json/NIST_SP800-171_rev3_catalog.json)

Design choice: one chunk per requirement. A requirement is the unit an
assessor talks about ("03.05.03 Multi-Factor Authentication"), so it is
also the unit we retrieve and cite. Using NIST's structured OSCAL data
instead of the PDF means we never split a requirement in half.
"""

from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path

CATALOG_URL = (
    "https://raw.githubusercontent.com/usnistgov/oscal-content/main/"
    "nist.gov/SP800-171/rev3/json/NIST_SP800-171_rev3_catalog.json"
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_PATH = DATA_DIR / "NIST_SP800-171_rev3_catalog.json"
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"

# OSCAL marks organization-defined parameters inline like this:
#   {{ insert: param, A.03.01.01.ODP.01 }}
_PARAM_RE = re.compile(r"\{\{\s*insert:\s*param,\s*([^}\s]+)\s*\}\}")


@dataclass
class Requirement:
    """One SP 800-171 requirement, flattened into searchable text."""

    req_id: str  # "03.05.03"
    title: str  # "Multi-Factor Authentication"
    family: str  # "Identification and Authentication"
    statement: str  # the requirement text an organization must meet
    discussion: str = ""  # NIST's guidance ("Discussion" in the PDF)
    withdrawn: bool = False
    withdrawn_note: str = ""  # e.g. "Incorporated into 03.01.12."
    objectives: list[str] = field(default_factory=list)  # assessment objectives

    def to_text(self) -> str:
        """The text that gets indexed and shown to the LLM."""
        lines = [f"{self.req_id} {self.title} (Family: {self.family})"]
        if self.withdrawn:
            lines.append(f"WITHDRAWN. {self.withdrawn_note}".strip())
            return "\n".join(lines)
        lines.append(f"Requirement:\n{self.statement}")
        if self.discussion:
            lines.append(f"Discussion:\n{self.discussion}")
        return "\n".join(lines)


def download_catalog(url: str = CATALOG_URL, dest: Path = RAW_PATH) -> Path:
    """Fetch the official OSCAL JSON from NIST's GitHub repo."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=60) as resp:  # noqa: S310 (fixed https URL)
        dest.write_bytes(resp.read())
    return dest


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
    """Turn the OSCAL catalog into a flat list of Requirements."""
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
                )
            )
    return reqs


def save_chunks(reqs: list[Requirement], path: Path = CHUNKS_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in reqs:
            f.write(json.dumps(asdict(r)) + "\n")
    return path


def load_chunks(path: Path = CHUNKS_PATH) -> list[Requirement]:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python -m nist_rag ingest` first."
        )
    with path.open(encoding="utf-8") as f:
        return [Requirement(**json.loads(line)) for line in f if line.strip()]


def ingest(download: bool = True) -> list[Requirement]:
    """Download (optional), parse, and save chunks. Returns the requirements."""
    if download or not RAW_PATH.exists():
        download_catalog()
    reqs = parse_catalog(json.loads(RAW_PATH.read_text(encoding="utf-8")))
    save_chunks(reqs)
    return reqs
