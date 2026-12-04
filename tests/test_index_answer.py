import pytest
from conftest import mk

from contractintel.access import USERS, can_read
from contractintel.answer import answer, build_prompt, classify_exposure
from contractintel.index import Index, View


@pytest.fixture
def small():
    return [mk("A-01", "The contractor shall pay liquidated damages for late completion", title="Delay Damages"),
            mk("A-02", "Payment terms are thirty days after the invoice", title="Payment"),
            mk("A-03", "Disputes are settled by arbitration in London", title="Disputes"),
            mk("A-04", "Site access must be given within fourteen days", title="Access")]  # fmt: skip


def test_bm25_ranks_the_matching_chunk_first(small):
    hits = View(small).search("liquidated damages", "bm25")
    assert hits[0].chunk["id"] == "A-01" and hits[0].rank == 1 and hits[0].score > 0


def test_all_methods_return_ranked_hits_and_unknown_method_fails(small):
    v = View(small)
    for m in ("bm25", "lsa", "hybrid"):
        scores = [h.score for h in v.search("payment invoice", m)]
        assert (
            scores == sorted(scores, reverse=True)
            and v.search("payment invoice", m)[0].chunk["id"] == "A-02"
        )
    with pytest.raises(ValueError):
        v.search("x", "dense")


def test_no_match_and_empty_view(small):
    assert View(small).search("xylophone", "hybrid") == []
    assert View([]).n == 0


def test_index_statistics_never_see_restricted_chunks(chunks):
    index = Index(chunks)
    user = USERS["viewer"]
    allowed = [c for c in chunks if can_read(user, c)]
    view = index.view(allowed)
    assert view.n == len(allowed) < len(chunks)
    restricted_only = {w for c in chunks if c not in allowed for w in View([c]).vocab} - set(
        view.vocab
    )
    assert restricted_only  # restricted text has words the viewer's index has never seen
    assert index.view(allowed) is view  # cached per access set


def test_abstains_when_the_question_is_outside_the_corpus(small):
    a = answer("What is the governing law of the moon base lease?", View(small))
    assert a.abstained and not a.citations


def test_answer_cites_only_retrieved_passages(small):
    a = answer("What are the payment terms?", View(small))
    assert not a.abstained and "[A-02 §1]" in a.citations and all(c in a.text for c in a.citations)


def test_exposure_answer_lists_flagged_clauses_with_citations(chunks):
    allowed = [c for c in chunks if can_read(USERS["counsel"], c)]
    a = answer("Which clauses expose us to delay claims?", Index(chunks).view(allowed))
    assert not a.abstained and 3 <= len(a.citations) <= 8 and "exposure: high" in a.text
    assert all(classify_exposure(h.chunk["text"]) >= 2 for h in a.hits)


@pytest.mark.parametrize(("text", "level"), [
    ("The Contractor is entitled to an extension of time. The Contractor shall also recover reasonable prolongation costs.", 3),
    ("A time extension shall be granted. No additional payment is due for any extension.", 2),
    ("The Owner must respond within 14 days, failing which the claim is deemed accepted.", 3),
    ("The Contractor shall procure all equipment and materials. The Owner supplies no equipment.", 0),
    ("The Contractor shall pay delay damages of 0.1% per day.", 0),
    ("The Owner shall review each design submission within 5 days. If the Owner exceeds this period, the excess is an Owner Delay.", 3),
])  # fmt: skip
def test_exposure_classifier_examples(text, level):
    assert classify_exposure(text) == level


def test_prompt_is_grounded_and_contains_only_given_sources(small):
    hits = View(small).search("arbitration", "bm25")
    prompt = build_prompt("Where are disputes heard?", hits)
    assert "ONLY the sources" in prompt and "[A-03 §1]" in prompt and "A-02" not in prompt
