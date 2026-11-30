"""Command line entry point.

    python -m nist_rag ingest                 # download + parse NIST's catalog
    python -m nist_rag search "mfa"           # retrieval only, no LLM, no API key
    python -m nist_rag ask "Do we need MFA?"  # full RAG answer
    python -m nist_rag chat                   # interactive loop
"""

from __future__ import annotations

import argparse
import sys
import textwrap

from .catalog import ingest, load_chunks
from .search import Index


def _load_env() -> None:
    try:
        from dotenv import load_dotenv  # keeps API keys in .env, out of source control
    except ImportError:
        return
    load_dotenv()


def _index() -> Index:
    try:
        return Index(load_chunks())
    except FileNotFoundError as e:
        sys.exit(str(e))


def cmd_ingest(args: argparse.Namespace) -> None:
    reqs = ingest(download=not args.offline)
    active = sum(not r.withdrawn for r in reqs)
    print(f"Ingested {len(reqs)} entries ({active} active requirements, "
          f"{len(reqs) - active} withdrawn) into data/chunks.jsonl")


def cmd_search(args: argparse.Namespace) -> None:
    for h in _index().search(args.query, k=args.k, include_withdrawn=True):
        r = h.requirement
        score = "exact" if h.reason == "id match" else f"{h.score:.2f}"
        print(f"[{r.req_id}] {r.title}  ({r.family}, score {score})")
        if args.verbose:
            print(textwrap.indent(r.to_text(), "    "), "\n")


def _print_answer(ans) -> None:
    print(ans.text.strip())
    if not ans.sources:
        return
    print(f"\nSources ({ans.backend}): " + ", ".join(
        f"{h.requirement.req_id} {h.requirement.title}" for h in ans.sources))
    if ans.uncited_sources:
        print(f"WARNING: model cited {ans.uncited_sources}, which were not in the "
              "retrieved excerpts. Verify against the standard.")


def cmd_ask(args: argparse.Namespace) -> None:
    from .answer import ask
    from .llm import get_backend

    _print_answer(ask(args.question, _index(), get_backend(args.backend), k=args.k))


def cmd_chat(args: argparse.Namespace) -> None:
    from .answer import ask
    from .llm import get_backend

    index, backend = _index(), get_backend(args.backend)
    print(f"NIST SP 800-171 Rev 3 assistant ({backend.name}). Ctrl+C or 'quit' to exit.")
    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if q.lower() in {"quit", "exit"}:
            return
        if q:
            _print_answer(ask(q, index, backend, k=args.k))


def main(argv: list[str] | None = None) -> None:
    _load_env()
    p = argparse.ArgumentParser(prog="nist_rag", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("ingest", help="download and parse the NIST catalog")
    s.add_argument("--offline", action="store_true", help="reuse data/ copy, no download")
    s.set_defaults(func=cmd_ingest)

    s = sub.add_parser("search", help="show matching requirements (no LLM)")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=5)
    s.add_argument("-v", "--verbose", action="store_true", help="print full text")
    s.set_defaults(func=cmd_search)

    for name, func, helptext in (("ask", cmd_ask, "answer one question"),
                                 ("chat", cmd_chat, "interactive Q&A")):
        s = sub.add_parser(name, help=helptext)
        if name == "ask":
            s.add_argument("question")
        s.add_argument("-k", type=int, default=5, help="requirements to retrieve")
        s.add_argument("--backend", choices=["claude", "ollama"],
                       help="overrides LLM_BACKEND")
        s.set_defaults(func=func)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
