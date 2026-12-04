"""Access control: classification clearance plus project scoping, enforced BEFORE retrieval."""

from __future__ import annotations

from dataclasses import dataclass, field

RANK = {"public": 0, "internal": 1, "confidential": 2}
CLEARANCE = {"viewer": 0, "analyst": 1, "counsel": 2}


@dataclass(frozen=True)
class User:
    name: str
    role: str
    projects: frozenset[str] = frozenset()


USERS = {
    "counsel": User("counsel", "counsel", frozenset({"ALPHA", "BETA", "GAMMA"})),
    "analyst_alpha": User("analyst_alpha", "analyst", frozenset({"ALPHA"})),
    "analyst_beta": User("analyst_beta", "analyst", frozenset({"BETA"})),
    "viewer": User("viewer", "viewer", frozenset({"ALPHA", "BETA", "GAMMA"})),
}  # fmt: skip


def can_read(user: User, chunk: dict) -> bool:
    """Public items are open to everyone. Others need clearance for the classification AND the project."""
    level = RANK[chunk["classification"]]
    if level == 0:
        return True
    return CLEARANCE[user.role] >= level and chunk["project"] in user.projects


@dataclass
class AuditLog:
    entries: list[dict] = field(default_factory=list)

    def record(
        self, user: User, query: str, visible: int, returned: list[str], abstained: bool
    ) -> None:
        self.entries.append({"user": user.name, "role": user.role, "query": query, "visible_chunks": visible,
                             "returned": returned, "abstained": abstained})  # fmt: skip
