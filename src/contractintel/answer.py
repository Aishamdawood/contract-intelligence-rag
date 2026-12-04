"""Cited answers: extractive by default, with a grounded prompt builder for an LLM generator."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .index import Hit, View

MIN_COVERAGE = 0.5
_EXPOSURE_QUERY = re.compile(
    r"\b(expos|risk|liab)\w*.*\bclaims?\b|\bclaims?\b.*\b(expos|risk)", re.I
)

_COST = (
    "prolongation costs",
    "delay costs",
    "resulting costs",
    "time and cost",
    "compensable",
    "standby",
)
_TIME = ("extension of time", "time extension", "extended accordingly", "extends time", "additional time",
         "adjusted by a fair", "owner delay", "extension")  # fmt: skip
_LIMITS = ("no additional payment", "but not to additional cost", "extension of time only", "supplies no equipment",
           "no adjustment to the completion date", "may not claim", "bears its own costs", "may reject any claim")  # fmt: skip


def classify_exposure(text: str) -> int:
    """Rule-based delay-claim exposure (0-3) from the clause text alone (it never sees labels)."""
    t = text.lower()
    if "deemed accepted" in t:
        return 3
    if "supplies no equipment" in t:
        return 0
    cost = any(p in t for p in _COST)
    time = any(p in t for p in _TIME)
    limited = any(p in t for p in _LIMITS)
    if (
        "review period" in t
        or "review each design" in t
        or "design documents" in t
        or "design submit" in t
    ):
        m = re.search(r"within (\d+) days|is (\d+) days", t)
        days = int(next(g for g in m.groups() if g)) if m else 99
        if "owner delay" in t:
            return 3 if days <= 7 else 2
        return 1
    if "change" in t and "price" in t:
        return 2 if "completion date" in t and "no adjustment" not in t else 1
    if "force majeure" in t or "beyond a party" in t:
        return 2 if cost else 1
    if cost and time:
        return 3
    if time and not limited:
        return 2
    if time and limited:
        return 2 if "owner delay" in t or "extension" in t else 1
    return 0


@dataclass
class Answer:
    question: str
    text: str
    citations: list[str] = field(default_factory=list)
    abstained: bool = False
    hits: list[Hit] = field(default_factory=list)


def cite(chunk: dict) -> str:
    return f"[{chunk['doc']} {chunk['section']}]"


def answer(question: str, view: View, method: str = "hybrid", k: int = 5) -> Answer:
    if view.n == 0 or view.coverage(question) < MIN_COVERAGE:
        return Answer(
            question, "I can't find this in the documents you have access to.", abstained=True
        )
    if _EXPOSURE_QUERY.search(question):
        hits = view.search(question, method, k=60)
        scored = [(classify_exposure(h.chunk["text"]), h) for h in hits]
        flagged = sorted((s for s in scored if s[0] >= 2), key=lambda s: (-s[0], s[1].rank))[:8]
        if not flagged:
            return Answer(
                question,
                "No clauses with delay-claim exposure were found in the documents you can access.",
                hits=hits[:k],
            )
        label = {3: "high", 2: "medium"}
        lines = [
            f"- {cite(h.chunk)} {h.chunk['title']}: {h.chunk['text']} (exposure: {label[s]})"
            for s, h in flagged
        ]
        return Answer(question, f"{len(flagged)} clauses expose the Owner to delay claims:\n" + "\n".join(lines),
                      [cite(h.chunk) for _, h in flagged], hits=[h for _, h in flagged])  # fmt: skip
    hits = view.search(question, method, k=k)
    if not hits:
        return Answer(
            question, "I can't find this in the documents you have access to.", abstained=True
        )
    top = hits[:3]
    lines = [f"- {cite(h.chunk)} {h.chunk['title']}: {h.chunk['text']}" for h in top]
    return Answer(
        question,
        "Most relevant passages:\n" + "\n".join(lines),
        [cite(h.chunk) for h in top],
        hits=hits,
    )


def build_prompt(question: str, hits: list[Hit]) -> str:
    """A grounded prompt for an LLM: answer only from the numbered sources and cite them."""
    sources = "\n".join(f"{cite(h.chunk)} {h.chunk['title']}: {h.chunk['text']}" for h in hits)
    return (
        "You are a contracts analyst. Answer the question using ONLY the sources below. "
        "Cite every claim with its bracketed label, for example [C-01 §3]. "
        "If the sources do not contain the answer, say you cannot find it.\n\n"
        f"Sources:\n{sources}\n\nQuestion: {question}\nAnswer:"
    )
