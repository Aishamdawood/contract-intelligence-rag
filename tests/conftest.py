import pytest

from contractintel.corpus import build_corpus


@pytest.fixture(scope="session")
def corpus():
    return build_corpus(seed=7)


@pytest.fixture(scope="session")
def chunks(corpus):
    return corpus["chunks"]


def mk(id_, text, cls="public", project="ALPHA", title="T", **kw):
    return {"id": id_, "doc": id_, "section": "§1", "title": title, "text": text,
            "classification": cls, "project": project, "type": "x", "exposure": 0} | kw  # fmt: skip
