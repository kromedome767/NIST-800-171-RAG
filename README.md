## About the project and what I learned

I wanted to create a project that is useful and gives me exposure to directing LLMs to create and refine potential solutions to problems. NIST and Cybersecurity Maturity Model Certification (CMMC) keep popping up in my feeds so I wanted to create something where I could ask a plain English question and receive a cited answer from the source.

There is a citation checker in this that checks every requirement the model cites was actually in the material it was given, but could potentially tell you everything is good when its not. An example might be correctly associating MFA to 3.5.3, but drawing the incorrect conclusion that MFA is not required for admins, or something like that.

When reading through the NIST docs, I was interested to see that REV2 is generally used for the audits and not totally deprecated after REV3. So, I directed Claude to add REV2 into here as well.

I had created a similar project for asking/answering questions about the tabletop game Warhammer 40k, but was concerned about publishing their rules. In the Warhammer game, there are many different rulebooks, supplements, codexes, errata, and other balance patches, so I wanted a one stop shop to ask questions since I'm not a professional and want to have smooth evenings with my friends rolling dice instead of researching.

Creating this seemed like an interesting way to demonstrate something a little more professional than board game rules.

Closing the citation and conclusion gap is my next goal.

# NIST-800-171-RAG

Ask questions about **NIST SP 800-171** (Rev 2 and Rev 3) and get answers cited to the
requirement number.

```
$ python -m nist_rag ask "Do we need MFA for non-privileged accounts?"
```

The answer quotes the requirement and cites it, like `[3.5.3]`. It works with the
Claude API or a **local model through Ollama**, so it can run with no data leaving
the machine.

![tests](https://github.com/kromedome767/NIST-800-171-RAG/actions/workflows/tests.yml/badge.svg)

## Why both revisions?

CMMC Level 2 is built on **Rev 2**. The CMMC rule incorporates "NIST SP 800-171 R2"
by reference ([32 CFR 170.14](https://www.ecfr.gov/current/title-32/subtitle-A/chapter-I/subchapter-G/part-170)).
NIST has since published **Rev 3** (May 2024) and marked Rev 2 as superseded. So
people working CMMC today need Rev 2, and need to understand Rev 3 for what comes
next. This tool searches either one.

| | Rev 2 | Rev 3 |
|---|---|---|
| Requirements | 110 (14 families) | 97 active + 33 withdrawn numbers (17 families) |
| ID format | `3.5.3` | `03.05.03` |
| Source used | NIST's official CSV | NIST's official OSCAL JSON |
| Default here | Yes (`NIST_REV=2`) | `--rev 3` |

The different ID formats keep citations unambiguous: `[3.5.3]` is always Rev 2,
`[03.05.03]` is always Rev 3.

---

## Quick start

### Option A: GitHub Codespaces (nothing to install)

1. On this repo, click **Code → Codespaces → Create codespace on main**.
2. Wait for setup to finish (it installs `requirements.txt` automatically).
3. In the terminal:

```bash
python -m nist_rag search "split tunneling"          # retrieval only, no API key needed
python -m nist_rag search "split tunneling" --rev 3  # same question against Rev 3
cp .env.example .env                                 # then paste your ANTHROPIC_API_KEY into .env
python -m nist_rag ask "What does 3.13.11 require?"
python -m nist_rag chat                              # interactive mode
pytest                                               # run the tests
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

NIST's source files and the parsed chunks are committed in `data/`, so after
`git clone` nothing else is downloaded. `python -m nist_rag ingest` refreshes them
from NIST (`--offline` re-parses the local copies).

## How it works

```mermaid
flowchart LR
    A2[Rev 2 CSV] -->|ingest| B[One chunk per<br/>requirement]
    A3[Rev 3 OSCAL JSON] -->|ingest| B
    B --> C[BM25 keyword index<br/>+ requirement-ID lookup]
    Q[Question + revision] --> C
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
| Ingest | `nist_rag/catalog.py` | Parses NIST's Rev 2 CSV and Rev 3 OSCAL catalog into one chunk per requirement. Rev 3 organization-defined parameters are shown as `[Assignment: ...]`, the way NIST prints them. |
| Retrieve | `nist_rag/search.py` | BM25 ranking plus exact lookup when the question names a requirement. `3.5.3` and `03.05.03` are both understood and normalized to the selected revision. Expands acronyms like MFA, CUI, POA&M. |
| Generate | `nist_rag/answer.py` | Sends the retrieved requirements to the model with strict rules: use only these, cite every claim, never invent organization-defined values. |
| Verify | `nist_rag/answer.py` | Flags any citation the model made to a requirement it was **not** given. A cheap, deterministic check for hallucinated citations. |
| Backends | `nist_rag/llm.py` | `claude` or `ollama`, same interface, chosen by one setting. |

This is a **pipeline**, not an agent: the steps are fixed and there is one model call
per question. The citation check is plain code, not a second model.

## Design decisions

**Structured sources, not PDFs.** NIST publishes both revisions in machine-readable
form. Parsing those means a requirement is never split mid-sentence and every chunk
carries its real ID and family.

**One chunk per requirement.** Assessors, SSPs and POA&Ms all speak in requirement
numbers, so that's the unit to retrieve and cite.

**BM25 instead of embeddings (for now).** Each corpus is about 100 requirements in
consistent NIST vocabulary. Keyword ranking is fast, needs no model download, runs
air-gapped, and every result can be explained. The tradeoff is weaker handling of
paraphrase ("keep logs" vs. "retain audit records"), partly covered by a small synonym
map. Embeddings can slot in behind the same `search()` interface.

**Two backends.** The Claude API gives the best answers. Ollama keeps everything on
local hardware, which matters in environments that handle CUI.

**Guardrails in the prompt and in code.** The model is told not to invent assignment
values and not to declare anyone compliant. The code independently checks its
citations. That check catches made-up requirement numbers; it does **not** catch a
model misdescribing a requirement it was actually given.

## Limitations

- A number typed in one revision's format is read as the selected revision's
  requirement. Requirements were renumbered, merged and withdrawn between Rev 2 and
  Rev 3, so `3.1.13` in Rev 2 and `03.01.13` in Rev 3 are not the same thing.
  A proper crosswalk is on the roadmap.
- Rev 2 requirements have no titles in NIST's data, only the requirement sentence.
- Assessment objectives (SP 800-171A) are not used yet.
- This is a reference aid. It does not perform or replace an assessment.

## Roadmap

- [ ] Rev 2 to Rev 3 crosswalk from NIST's transition mapping tables
- [ ] SP 800-171A assessment objectives ("how would an assessor check this?")
- [ ] Optional embedding retriever, compared against BM25 on a small eval set
- [ ] Simple web UI

## Data sources and license

- Rev 3: NIST's [oscal-content](https://github.com/usnistgov/oscal-content)
  repository, which NIST dedicates to the public domain (CC0).
- Rev 2: NIST's security requirements CSV from the
  [SP 800-171 Rev 2 publication page](https://csrc.nist.gov/pubs/sp/800/171/r2/upd1/final).
  NIST notes the PDF is the authoritative source.

Code in this repo is MIT licensed.
