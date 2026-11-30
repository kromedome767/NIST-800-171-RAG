"""Command line entry point.

    python -m nist_rag ingest                      # download + parse both revisions
    python -m nist_rag search "mfa"                # retrieval only, no LLM, no API key
    python -m nist_rag ask "Do we need MFA?"       # full RAG answer (Rev 2 by default)
    python -m nist_rag ask "..." --rev 3           # ask against Rev 3 instead
    python -m nist_rag chat                        # interactive loop

Revision defaults to NIST_REV from .env, or 2 (what CMMC Level 2 uses).
"""

from __future__ import annotations

import argparse
import os
import sys
import textwrap

from .catalog import REVISIONS, chunks_path, ingest, load_chunks
from .search import Index


def _load_env() -> None:
    try:
        from dotenv import load_dotenv  # keeps API keys in .env, out of source control
    except ImportError:
        return
    load_dotenv()


def _rev(args: argparse.Namespace) -> str:
    rev = args.rev or os.environ.get("NIST_REV", "2")
    if rev not in REVISIONS:
        sys.exit(f"Unknown revision '{rev}'. Use 2 or 3.")
    return rev


def _index(rev: str) -> Index:
    try:
        return Index(load_chunks(rev))
    except FileNotFoundError as e:
        sys.exit(str(e))


def cmd_ingest(args: argparse.Namespace) -> None:
    revs = [args.rev] if args.rev else list(REVISIONS)
    for rev in revs:
        try:
            reqs = ingest(rev, download_fresh=not args.offline)
        except OSError as e:
            sys.exit(f"Rev {rev}: download failed ({e}). Try --offline to use the copy in data/.")
        active = sum(not r.withdrawn for r in reqs)
        print(f"Rev {rev}: {len(reqs)} entries ({active} active, "
              f"{len(reqs) - active} withdrawn) -> {chunks_path(rev).name}")


def cmd_search(args: argparse.Namespace) -> None:
    rev = _rev(args)
    print(f"SP 800-171 Rev {rev}")
    for h in _index(rev).search(args.query, k=args.k, include_withdrawn=True):
        r = h.requirement
        score = "exact" if h.reason == "id match" else f"{h.score:.2f}"
        summary = r.title or textwrap.shorten(r.statement, 70, placeholder="...")
        print(f"[{r.req_id}] {summary}  ({r.family}, score {score})")
        if args.verbose:
            print(textwrap.indent(r.to_text(), "    "), "\n")


def _print_answer(ans) -> None:
    print(ans.text.strip())
    if not ans.sources:
        return
    print(f"\nSources (SP 800-171 Rev {ans.rev}, {ans.backend}): " + ", ".join(
        h.requirement.req_id for h in ans.sources))
    if ans.uncited_sources:
        print(f"WARNING: model cited {ans.uncited_sources}, which were not in the "
              "retrieved excerpts. Verify against the standard.")


def cmd_ask(args: argparse.Namespace) -> None:
    from .answer import ask
    from .llm import get_backend

    _print_answer(ask(args.question, _index(_rev(args)), get_backend(args.backend), k=args.k))


def cmd_chat(args: argparse.Namespace) -> None:
    from .answer import ask
    from .llm import get_backend

    rev = _rev(args)
    index, backend = _index(rev), get_backend(args.backend)
    print(f"NIST SP 800-171 Rev {rev} assistant ({backend.name}). Ctrl+C or 'quit' to exit.")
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

    def add_rev(s):
        s.add_argument("--rev", choices=list(REVISIONS),
                       help="SP 800-171 revision (default: NIST_REV or 2)")

    s = sub.add_parser("ingest", help="download and parse NIST's source files")
    s.add_argument("--offline", action="store_true", help="reuse data/ copies, no download")
    s.add_argument("--rev", choices=list(REVISIONS), help="only this revision (default: both)")
    s.set_defaults(func=cmd_ingest)

    s = sub.add_parser("search", help="show matching requirements (no LLM)")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=5)
    s.add_argument("-v", "--verbose", action="store_true", help="print full text")
    add_rev(s)
    s.set_defaults(func=cmd_search)

    for name, func, helptext in (("ask", cmd_ask, "answer one question"),
                                 ("chat", cmd_chat, "interactive Q&A")):
        s = sub.add_parser(name, help=helptext)
        if name == "ask":
            s.add_argument("question")
        s.add_argument("-k", type=int, default=5, help="requirements to retrieve")
        s.add_argument("--backend", choices=["claude", "ollama"],
                       help="overrides LLM_BACKEND")
        add_rev(s)
        s.set_defaults(func=func)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
