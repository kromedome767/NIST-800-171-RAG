# NIST-800-171-RAG

Ask questions about **NIST SP 800-171 Rev 3** and get answers cited to the requirement number.

```
$ python -m nist_rag ask "Do we need MFA for non-privileged accounts?"
```

The answer quotes the requirement and cites it, like `[03.05.03]`. It works with the
Claude API or a **local model through Ollama**, so it can run with no data leaving
the machine.

![tests](https://github.com/kromedome767/NIST-800-171-RAG/actions/workflows/tests.yml/badge.svg)

---

## Quick start

### Option A: GitHub Codespaces (nothing to install)

1. On this repo, click **Code → Codespaces → Create codespace on main**.
2. Wait for setup to finish (it installs `requirements.txt` automatically).
3. In the terminal:

```bash
python -m nist_rag search "media sanitization"   # retrieval only, no API key needed
cp .env.example .env                             # then paste your ANTHROPIC_API_KEY into .env
python -m nist_rag ask "What does 3.13.8 require?"
python -m nist_rag chat                          # interactive mode
pytest                                           # run the tests
```

### Option B: Local, fully offline with Ollama

```bash
git clone https://github.com/kromedome767/NIST-800-171-RAG
cd NIST-800-171-RAG
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

ollama pull llama3.2
python -m nist_rag ask "Do we need FIPS validated crypto?" --backend ollama
```

The NIST catalog is already committed in `data/`, so after `git clone` nothing else
is downloaded. `python -m nist_rag ingest` refreshes it from NIST.

## How it works

```mermaid
flowchart LR
    A[NIST OSCAL JSON<br/>official, structured] -->|ingest| B[One chunk per<br/>requirement]
    B --> C[BM25 keyword index<br/>+ requirement-ID lookup]
    Q[Question] --> C
    C -->|top 5 requirements| P[Prompt: answer only<br/>from these, cite IDs]
    P --> L{LLM_BACKEND}
    L -->|claude| CL[Anthropic API]
    L -->|ollama| OL[Local model]
    CL --> V[Citation check]
    OL --> V
    V --> R[Answer + sources]
```

| Step | File | What it does |
|---|---|---|
| Ingest | `nist_rag/catalog.py` | Parses NIST's OSCAL catalog into 130 entries (97 active requirements, 33 withdrawn). Fills organization-defined parameters as `[Assignment: ...]`, the way the PDF prints them. |
| Retrieve | `nist_rag/search.py` | BM25 ranking plus exact lookup when the question names a requirement (`3.1.1`, `03.01.01`). Expands acronyms like MFA, CUI, POA&M. |
| Generate | `nist_rag/answer.py` | Sends the retrieved requirements to the model with strict rules: use only these, cite every claim, never invent organization-defined values. |
| Verify | `nist_rag/answer.py` | Flags any citation the model made to a requirement it was **not** given, a cheap check for hallucinations. |
| Backends | `nist_rag/llm.py` | `claude` or `ollama`, same interface, chosen by one setting. |

## Design decisions

**Structured source, not the PDF.** NIST publishes 800-171 Rev 3 in
[OSCAL](https://pages.nist.gov/OSCAL/), a machine-readable format. Parsing that
instead of PDF text means a requirement is never split mid-sentence and every chunk
carries its real ID, family and title.

**One chunk per requirement.** Assessors, SSPs and POA&Ms all speak in requirement
numbers, so that's the unit to retrieve and cite.

**BM25 instead of embeddings (for now).** The corpus is about 100 requirements in
consistent NIST vocabulary. Keyword ranking is fast, needs no model download, runs
air-gapped, and every result can be explained. The tradeoff is weaker handling of
paraphrase ("keep logs" vs. "retain audit records"), partly covered by a small synonym
map. Embeddings can slot in behind the same `search()` interface.

**Two backends.** The Claude API gives the best answers. Ollama keeps everything on
local hardware, which matters in environments that handle CUI.

**Guardrails in the prompt and in code.** The model is told not to invent assignment
values and not to declare anyone compliant. The code independently checks its
citations.

## Limitations

- Covers SP 800-171 Rev 3 only. A short ID like `3.5.3` is read as Rev 3's
  `03.05.03`. Requirements were renumbered, merged and withdrawn between Rev 2 and
  Rev 3, so a Rev 2 number may not point at the same requirement.
- Assessment objectives are parsed but not yet used in answers.
- This is a reference aid. It does not perform or replace an assessment.

## Roadmap

- [ ] Rev 2 to Rev 3 crosswalk
- [ ] Use assessment objectives for "how would an assessor check this?" questions
- [ ] Optional embedding retriever, compared against BM25 on a small eval set
- [ ] Simple web UI

## What I learned

<!-- Write this in your own words once you've worked through the code. -->

## Data source and license

Requirement text comes from NIST's
[oscal-content](https://github.com/usnistgov/oscal-content) repository, which NIST
dedicates to the public domain (CC0). Code in this repo is MIT licensed.
