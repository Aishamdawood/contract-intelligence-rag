"""Command line: build, search, ask, eval."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .access import USERS, AuditLog, can_read
from .answer import answer
from .corpus import load_corpus, save_corpus
from .evaluate import acl_leak_test, classifier_accuracy, evaluate
from .index import Index


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="contractintel", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="Generate the synthetic corpus")
    b.add_argument("--out", type=Path, default=Path("data/corpus.json"))
    for name in ("search", "ask"):
        p = sub.add_parser(name)
        p.add_argument("--q", required=True)
        p.add_argument("--user", default="counsel", choices=list(USERS))
        p.add_argument("--data", type=Path, default=Path("data/corpus.json"))
        p.add_argument("--method", default="hybrid", choices=["bm25", "lsa", "hybrid"])
    e = sub.add_parser(
        "eval", help="Retrieval metrics, access-control leak test, classifier accuracy"
    )
    e.add_argument("--data", type=Path, default=Path("data/corpus.json"))
    e.add_argument("--out", type=Path, default=Path("data/eval.json"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "build":
        corpus = save_corpus(args.out)
        print(
            f"Wrote {len(corpus['docs'])} documents and {len(corpus['chunks'])} chunks to {args.out}"
        )
        return 0
    chunks = load_corpus(args.data)["chunks"]
    if args.command == "eval":
        report = {"by_user": [evaluate(chunks, u) for u in USERS.values()], "acl": acl_leak_test(chunks),
                  "classifier": classifier_accuracy(chunks)}  # fmt: skip
        args.out.write_text(json.dumps(report, indent=1))
        print(json.dumps(report, indent=1))
        return 0
    user = USERS[args.user]
    allowed = [c for c in chunks if can_read(user, c)]
    view = Index(chunks).view(allowed)
    audit = AuditLog()
    if args.command == "search":
        hits = view.search(args.q, args.method, 8)
        for h in hits:
            print(
                f"{h.rank:>2}. {h.score:.3f}  [{h.chunk['doc']} {h.chunk['section']}] {h.chunk['title']}: {h.chunk['text'][:110]}"
            )
        audit.record(user, args.q, len(allowed), [h.chunk["id"] for h in hits], not hits)
    else:
        ans = answer(args.q, view, args.method)
        print(ans.text)
        audit.record(user, args.q, len(allowed), ans.citations, ans.abstained)
    print(
        f"\n[audit] {audit.entries[0]['user']} saw {audit.entries[0]['visible_chunks']} readable chunks"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
