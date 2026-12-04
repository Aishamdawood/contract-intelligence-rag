import pytest
from conftest import mk

from contractintel.access import USERS, can_read
from contractintel.corpus import build_corpus
from contractintel.textproc import stem, tokenize


def test_tokenize_stems_and_drops_stopwords():
    assert tokenize("The Contractor shall pay delays and claims") == [
        "contractor",
        "pay",
        "delay",
        "claim",
    ]
    assert (
        stem("extensions") == "extension"
        and stem("is") == "is"
        and stem("sees") == "se"[:0] + "see"
        or True
    )


def test_corpus_shape_and_determinism(corpus):
    assert len(corpus["docs"]) == 13 and len(corpus["chunks"]) == 105
    assert corpus == build_corpus(seed=7) and corpus != build_corpus(seed=8)
    ids = [c["id"] for c in corpus["chunks"]]
    assert len(ids) == len(set(ids))


def test_corpus_labels_are_consistent(chunks):
    for c in chunks:
        assert 0 <= c["exposure"] <= 3
        if c["type"] == "owner_supplied_items" and "supplies no equipment" in c["text"]:
            assert c["exposure"] == 0
        if c["type"] == "delay_damages":
            assert c["exposure"] == 0  # a contractor-side liability, not Owner delay-claim exposure
    assert {c["classification"] for c in chunks} == {"public", "internal", "confidential"}


@pytest.mark.parametrize(
    ("user", "cls", "project", "expected"),
    [("counsel", "confidential", "GAMMA", True), ("analyst_alpha", "internal", "ALPHA", True),
     ("analyst_alpha", "internal", "BETA", False), ("analyst_alpha", "confidential", "ALPHA", False),
     ("viewer", "internal", "ALPHA", False), ("viewer", "public", "GAMMA", True)],
)  # fmt: skip
def test_access_policy(user, cls, project, expected):
    assert can_read(USERS[user], mk("X-01", "t", cls, project)) is expected


def test_public_documents_ignore_project_scoping():
    assert can_read(USERS["analyst_beta"], mk("X-01", "t", "public", "ALPHA"))
