"""Evaluation framework: retrieval metrics, access-control leak test, abstention, and classifier accuracy."""

from __future__ import annotations

import math

from .access import USERS, User, can_read
from .answer import answer, classify_exposure
from .index import Index

# question, relevance rule over a chunk (None means the question is unanswerable)
GOLD = [
    ("Which clauses expose us to delay claims?", lambda c: c["exposure"] >= 2),
    ("What is the liquidated damages rate for late completion?", lambda c: c["type"] == "delay_damages"),
    ("How many days notice must the contractor give to claim a time extension?", lambda c: c["type"] in ("extension_of_time", "claims_notice")),
    ("What is the cap on the contractor's liability?", lambda c: c["type"] == "liability_cap"),
    ("Can the contractor claim for events outside its control such as epidemics?", lambda c: c["type"] == "force_majeure"),
    ("When must the owner hand over the site?", lambda c: c["type"] == "access_to_site"),
    ("How long does the owner have to review design submissions?", lambda c: c["type"] == "design_approval"),
    ("What happens if owner-furnished equipment arrives late?", lambda c: c["type"] == "owner_supplied_items"),
    ("What are the payment terms and retention?", lambda c: c["type"] == "payment"),
    ("When can the owner terminate for contractor default?", lambda c: c["type"] == "termination"),
    ("How are disputes resolved and where is the arbitration seated?", lambda c: c["type"] == "dispute_resolution"),
    ("Which change orders added time to the schedule?", lambda c: c.get("adds_time", False)),
    ("Which claims allege owner-caused delay?", lambda c: c.get("owner_caused", False)),
    ("What is the governing law of the moon base lease?", None),
]  # fmt: skip


def _metrics(ranked_ids: list[str], relevant: set[str], k: int = 10) -> dict:
    top = ranked_ids[:k]
    hits = [1 if i in relevant else 0 for i in top]
    rr = next((1 / (r + 1) for r, h in enumerate(hits) if h), 0.0)
    dcg = sum(h / math.log2(r + 2) for r, h in enumerate(hits))
    ideal = sum(1 / math.log2(r + 2) for r in range(min(len(relevant), k)))
    return {"p5": sum(hits[:5]) / 5, "recall10": sum(hits) / min(len(relevant), k) if relevant else 0.0,
            "mrr": rr, "ndcg10": dcg / ideal if ideal else 0.0}  # fmt: skip


def evaluate(chunks: list[dict], user: User | None = None) -> dict:
    user = user or USERS["counsel"]
    index = Index(chunks)
    allowed = [c for c in chunks if can_read(user, c)]
    view = index.view(allowed)
    methods = {}
    for method in ("bm25", "lsa", "hybrid"):
        rows = []
        for q, rule in GOLD:
            if rule is None:
                continue
            relevant = {c["id"] for c in allowed if rule(c)}
            if not relevant:
                continue
            rows.append(_metrics([h.chunk["id"] for h in view.search(q, method, 10)], relevant))
        methods[method] = {k: round(sum(r[k] for r in rows) / len(rows), 4) for k in rows[0]} | {
            "questions": len(rows)
        }
    unanswerable = [q for q, rule in GOLD if rule is None]
    return {"user": user.name, "visible_chunks": len(allowed), "methods": methods,
            "abstains_on_unanswerable": all(answer(q, view).abstained for q in unanswerable)}  # fmt: skip


def acl_leak_test(chunks: list[dict]) -> dict:
    """Run every question as every user and count restricted chunks that surface anywhere."""
    index, leaks, checked = Index(chunks), 0, 0
    for user in USERS.values():
        allowed = [c for c in chunks if can_read(user, c)]
        allowed_ids = {c["id"] for c in allowed}
        view = index.view(allowed)
        for q, _ in GOLD:
            for method in ("bm25", "lsa", "hybrid"):
                for h in view.search(q, method, 20):
                    checked += 1
                    leaks += h.chunk["id"] not in allowed_ids
            ans = answer(q, view)
            leaks += sum(1 for h in ans.hits if h.chunk["id"] not in allowed_ids)
            for label in ans.citations:
                doc = label.strip("[]").split(" ")[0]
                leaks += not any(c["doc"] == doc for c in allowed)
    return {"results_checked": checked, "leaks": leaks}


def classifier_accuracy(chunks: list[dict]) -> dict:
    """How well the text-only exposure classifier matches the generator's labels (contract clauses)."""
    rows = [
        (classify_exposure(c["text"]), c["exposure"]) for c in chunks if c["doc"].startswith("C-")
    ]
    exact = sum(p == t for p, t in rows) / len(rows)
    flagged_true = sum(t >= 2 for _, t in rows)
    tp = sum(p >= 2 and t >= 2 for p, t in rows)
    fp = sum(p >= 2 and t < 2 for p, t in rows)
    return {"clauses": len(rows), "exact_match": round(exact, 4),
            "high_exposure_precision": round(tp / (tp + fp), 4) if tp + fp else 0.0,
            "high_exposure_recall": round(tp / flagged_true, 4) if flagged_true else 0.0}  # fmt: skip
