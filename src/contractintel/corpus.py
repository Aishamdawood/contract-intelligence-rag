"""A synthetic contract corpus with known clause types and exposure labels.

ILLUSTRATIVE ONLY. Every clause is generated from templates written for this project; none comes
from a real contract. Each chunk carries the generator's ground truth (clause type, and a delay-claim
exposure level from the Owner's point of view) so retrieval and classification can be measured.

Exposure levels: 0 none, 1 low, 2 medium, 3 high.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

CLAUSES = ["time_for_completion", "extension_of_time", "owner_delay", "access_to_site", "owner_supplied_items",
           "design_approval", "change_orders", "delay_damages", "liability_cap", "force_majeure",
           "claims_notice", "payment", "termination", "dispute_resolution"]  # fmt: skip
TITLES = {
    "time_for_completion": "Time for Completion", "extension_of_time": "Extension of Time", "owner_delay": "Owner Delay",
    "access_to_site": "Access to Site", "owner_supplied_items": "Owner-Supplied Items", "design_approval": "Design Review",
    "change_orders": "Changes", "delay_damages": "Delay Damages", "liability_cap": "Limitation of Liability",
    "force_majeure": "Force Majeure", "claims_notice": "Claims Procedure", "payment": "Payment",
    "termination": "Termination", "dispute_resolution": "Disputes",
}  # fmt: skip

DOCS = [  # id, type, project, classification
    ("C-01", "contract", "ALPHA", "confidential"), ("C-02", "contract", "ALPHA", "internal"),
    ("C-03", "contract", "BETA", "confidential"), ("C-04", "contract", "BETA", "internal"),
    ("C-05", "contract", "GAMMA", "confidential"), ("C-06", "contract", "GAMMA", "public"),
    ("CO-01", "change_order", "ALPHA", "internal"), ("CO-02", "change_order", "BETA", "internal"),
    ("CO-03", "change_order", "BETA", "confidential"), ("CO-04", "change_order", "GAMMA", "internal"),
    ("CL-01", "claim", "ALPHA", "confidential"), ("CL-02", "claim", "BETA", "confidential"),
    ("CL-03", "claim", "GAMMA", "confidential"),
]  # fmt: skip
OWNER_CAUSES = {
    "late design review by the Owner",
    "late access to the Site",
    "late delivery of Owner-furnished equipment",
}
OTHER_CAUSES = {"an extreme weather event", "unforeseen ground conditions"}


def _params(rng: random.Random) -> dict:
    return {
        "completion_days": rng.choice([540, 600, 720, 810, 900]), "eot_notice_days": rng.choice([7, 14, 21, 28]),
        "prolongation": rng.random() < 0.5, "access_days": rng.choice([7, 14, 30]), "access_cost": rng.random() < 0.5,
        "has_ofe": rng.random() < 0.6, "ofe_cost": rng.random() < 0.5, "review_days": rng.choice([5, 7, 14, 21]),
        "review_claim": rng.random() < 0.6, "co_time": rng.random() < 0.7, "ld_rate": rng.choice([0.05, 0.1, 0.15, 0.2]),
        "ld_cap": rng.choice([5, 10, 15]), "cap_pct": rng.choice([50, 100, 150]), "fm_cost": rng.random() < 0.4,
        "claim_days": rng.choice([14, 21, 28]), "deemed": rng.random() < 0.4, "deemed_days": rng.choice([14, 21]),
        "pay_days": rng.choice([30, 45, 60]), "retention": rng.choice([5, 10]), "cure_days": rng.choice([14, 28, 30]),
        "rules": rng.choice(["ICC", "LCIA", "SCCA"]), "seat": rng.choice(["Riyadh", "London", "Dubai"]),
    }  # fmt: skip


def _clause(kind: str, p: dict, v: int) -> tuple[str, int]:
    """Return (text, exposure level) for clause ``kind`` using phrasing variant ``v`` (0-2)."""
    if kind == "time_for_completion":
        return (["The Contractor shall achieve Completion within {completion_days} days from the Commencement Date.",
                 "Completion of the Works must occur no later than {completion_days} days after the Commencement Date, subject only to adjustment under this Contract.",
                 "The Time for Completion is {completion_days} days counted from the Commencement Date."][v].format(**p), 0)  # fmt: skip
    if kind == "extension_of_time":
        cost = (
            " The Contractor shall also recover reasonable prolongation costs."
            if p["prolongation"]
            else " No additional payment is due for any extension."
        )
        head = ["The Contractor is entitled to an extension of time for any delay caused by a Relief Event, provided notice is given within {eot_notice_days} days of becoming aware of it.",
                "Where a Relief Event delays Completion, the Completion Date shall be adjusted by a fair and reasonable period, if the Contractor submits a notice within {eot_notice_days} days.",
                "A time extension shall be granted for delays beyond the Contractor's control upon written notice given not later than {eot_notice_days} days after the cause arises."][v]  # fmt: skip
        return head.format(**p) + cost, 3 if p["prolongation"] else 2
    if kind == "owner_delay":
        cost = (
            " and its reasonable delay costs"
            if p["prolongation"]
            else " but not to additional cost"
        )
        return (["Any act, omission or breach by the Owner that delays the Works is an Owner Delay and entitles the Contractor to additional time{c}.",
                 "Where the Owner or its representatives fail to perform an obligation on time, the resulting delay is compensable in time{c}.",
                 "Delay attributable to the Owner, including late decisions, instructions or payments, gives the Contractor relief from delay damages and an extension of time{c}."][v].format(c=cost), 3 if p["prolongation"] else 2)  # fmt: skip
    if kind == "access_to_site":
        tail = (
            " Late access is an Owner Delay and the Contractor may recover its resulting costs."
            if p["access_cost"]
            else " Late access entitles the Contractor to an extension of time only."
        )
        head = ["The Owner shall give the Contractor access to the Site within {access_days} days of the Commencement Date.",
                "Possession of the Site shall be given by the Owner not later than {access_days} days after the Commencement Date.",
                "Site access is an Owner obligation to be fulfilled within {access_days} days of the Commencement Date."][v]  # fmt: skip
        return head.format(**p) + tail, 3 if p["access_cost"] else 2
    if kind == "owner_supplied_items":
        if not p["has_ofe"]:
            return (
                "The Contractor shall procure all equipment and materials. The Owner supplies no equipment.",
                0,
            )
        tail = (
            " Late delivery is an Owner Delay entitling the Contractor to time and cost."
            if p["ofe_cost"]
            else " Late delivery entitles the Contractor to an extension of time only."
        )
        head = ["The Owner shall deliver the Owner-Furnished Equipment to the Site by the dates in the Schedule.",
                "Equipment supplied by the Owner must reach the Site on the agreed dates.",
                "Owner-supplied materials are to be delivered in accordance with the Schedule."][v]  # fmt: skip
        return head + tail, 3 if p["ofe_cost"] else 2
    if kind == "design_approval":
        tail = (
            " If the Owner exceeds this period, the excess is an Owner Delay."
            if p["review_claim"]
            else " The Contractor may not claim time for review periods."
        )
        head = ["The Owner shall review each design submission within {review_days} days.",
                "Design documents shall be returned by the Owner with comments within {review_days} days of receipt.",
                "The Owner's review period for design submittals is {review_days} days."][v]  # fmt: skip
        level = (3 if p["review_days"] <= 7 else 2) if p["review_claim"] else 1
        return head.format(**p) + tail, level
    if kind == "change_orders":
        t = (
            " and on the Completion Date"
            if p["co_time"]
            else "; no adjustment to the Completion Date shall be made"
        )
        return (["The Owner may instruct changes to the Works. Each change order shall state its effect on price{t}.",
                 "Variations require a written Change Order specifying the cost impact{t}.",
                 "No change is valid unless documented in a Change Order stating the price adjustment{t}."][v].format(t=t), 2 if p["co_time"] else 1)  # fmt: skip
    if kind == "delay_damages":
        return (["If the Contractor fails to achieve Completion by the Completion Date it shall pay delay damages of {ld_rate}% of the Contract Price per day, capped at {ld_cap}% of the Contract Price.",
                 "Liquidated damages for late completion accrue at {ld_rate}% of the Contract Price for each day of delay up to a maximum of {ld_cap}%.",
                 "The Contractor shall pay the Owner a daily delay penalty of {ld_rate}% of the Contract Price, not exceeding {ld_cap}% in total."][v].format(**p), 0)  # fmt: skip
    if kind == "liability_cap":
        return (["The Contractor's total liability under this Contract shall not exceed {cap_pct}% of the Contract Price.",
                 "Aggregate liability of the Contractor is limited to {cap_pct}% of the Contract Price.",
                 "In no event shall the Contractor's liability exceed an amount equal to {cap_pct}% of the Contract Price."][v].format(**p), 0)  # fmt: skip
    if kind == "force_majeure":
        tail = (
            " The Contractor may recover costs of demobilisation and standby."
            if p["fm_cost"]
            else " Each Party bears its own costs."
        )
        head = ["Neither Party is liable for delay caused by Force Majeure, and the Completion Date is extended accordingly.",
                "Events beyond a Party's reasonable control, such as war, natural disaster or epidemic, excuse delay and give an extension of time.",
                "A Force Majeure event suspends affected obligations and extends time."][v]  # fmt: skip
        return head + tail, 2 if p["fm_cost"] else 1
    if kind == "claims_notice":
        tail = (
            " The Owner must respond within {deemed_days} days, failing which the claim is deemed accepted."
            if p["deemed"]
            else " The Owner may reject any claim notified late."
        )
        head = ["The Contractor shall notify any claim within {claim_days} days of the event.",
                "Claims must be notified in writing within {claim_days} days after the Contractor becomes aware of the circumstances.",
                "A written claim notice is required within {claim_days} days of the triggering event."][v]  # fmt: skip
        return (head + tail).format(**p), 3 if p["deemed"] else 1
    if kind == "payment":
        return (["The Owner shall pay each undisputed invoice within {pay_days} days and may retain {retention}% of each payment until Completion.",
                 "Payment terms are {pay_days} days from receipt of a valid invoice, with {retention}% retention.",
                 "Invoices are payable {pay_days} days after receipt; a retention of {retention}% applies."][v].format(**p), 0)  # fmt: skip
    if kind == "termination":
        return (["The Owner may terminate the Contract for Contractor default if the default is not remedied within {cure_days} days of notice.",
                 "Where the Contractor fails to cure a material breach within {cure_days} days of written notice, the Owner may terminate.",
                 "Termination for default requires a {cure_days}-day cure period following notice."][v].format(**p), 0)  # fmt: skip
    return (["Disputes shall first be referred to senior management, then to adjudication, and finally to arbitration under {rules} rules seated in {seat}.",
             "Any dispute is resolved by negotiation, then mediation, and failing that by binding arbitration in {seat} under {rules} rules.",
             "The Parties agree to arbitrate unresolved disputes in {seat} in accordance with {rules} rules."][v].format(**p), 0)  # fmt: skip


def build_corpus(seed: int = 7) -> dict:
    rng = random.Random(seed)
    docs, chunks = [], []
    contracts = [d for d in DOCS if d[1] == "contract"]
    for doc_id, kind, project, cls in DOCS:
        docs.append({"id": doc_id, "type": kind, "project": project, "classification": cls})
        if kind == "contract":
            p = _params(rng)
            for i, clause in enumerate(CLAUSES, start=1):
                text, level = _clause(clause, p, rng.randrange(3))
                chunks.append({"id": f"{doc_id}-{i:02d}", "doc": doc_id, "section": f"§{i}", "title": TITLES[clause],
                               "text": text, "type": clause, "exposure": level, "project": project, "classification": cls})  # fmt: skip
        elif kind == "change_order":
            days = rng.choice([0, 0, 14, 21, 30, 45])
            parent = rng.choice([c[0] for c in contracts if c[2] == project])
            parts = [("co_description", "Description", f"Change Order {doc_id} under contract {parent} adds additional piping works requested by the Owner."),
                     ("co_time", "Time impact", f"This change order extends the Completion Date by {days} days." if days else "This change order makes no change to the Completion Date."),
                     ("co_cost", "Cost impact", f"The Contract Price is increased by {rng.choice([120, 250, 400, 800])} thousand USD.")]  # fmt: skip
            for i, (t, title, text) in enumerate(parts, start=1):
                chunks.append({"id": f"{doc_id}-{i:02d}", "doc": doc_id, "section": f"§{i}", "title": title, "text": text,
                               "type": t, "exposure": 2 if (t == "co_time" and days) else 0, "project": project,
                               "classification": cls, "adds_time": bool(days) if t == "co_time" else False})  # fmt: skip
        else:
            cause = rng.choice(sorted(OWNER_CAUSES | OTHER_CAUSES))
            parent = rng.choice([c[0] for c in contracts if c[2] == project])
            days = rng.choice([21, 35, 60, 90])
            parts = [("claim_notice_doc", "Notice", f"The Contractor gives notice under contract {parent} of a claim for {days} days of delay."),
                     ("claim_basis", "Basis", f"The claim arises from {cause}."),
                     ("claim_quantum", "Quantum", f"The Contractor claims prolongation costs of {rng.choice([0.6, 1.2, 2.5])} million USD.")]  # fmt: skip
            for i, (t, title, text) in enumerate(parts, start=1):
                chunks.append({"id": f"{doc_id}-{i:02d}", "doc": doc_id, "section": f"§{i}", "title": title, "text": text,
                               "type": t, "exposure": 3 if t == "claim_basis" and cause in OWNER_CAUSES else 0, "project": project,
                               "classification": cls, "owner_caused": cause in OWNER_CAUSES if t == "claim_basis" else False})  # fmt: skip
    return {"docs": docs, "chunks": chunks}


def save_corpus(path: str | Path, seed: int = 7) -> dict:
    corpus = build_corpus(seed)
    Path(path).write_text(json.dumps(corpus, indent=1))
    return corpus


def load_corpus(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())
