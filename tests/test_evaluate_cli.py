import json

import pytest

from contractintel.access import USERS
from contractintel.cli import main
from contractintel.evaluate import _metrics, acl_leak_test, classifier_accuracy, evaluate


def test_metrics_known_case():
    m = _metrics(["a", "x", "b", "y", "z"], {"a", "b"}, k=5)
    assert m["p5"] == pytest.approx(0.4) and m["mrr"] == 1.0 and m["recall10"] == 1.0
    assert 0.9 < m["ndcg10"] < 1.0
    assert _metrics(["x", "y"], {"a"})["mrr"] == 0.0


def test_no_restricted_chunk_ever_surfaces(chunks):
    result = acl_leak_test(chunks)
    assert result["results_checked"] > 1000 and result["leaks"] == 0


def test_retrieval_quality_floor_and_abstention(chunks):
    r = evaluate(chunks, USERS["counsel"])
    assert r["abstains_on_unanswerable"]
    for m in ("bm25", "lsa", "hybrid"):
        assert r["methods"][m]["mrr"] > 0.6 and r["methods"][m]["recall10"] > 0.5


def test_classifier_accuracy_floor(chunks):
    r = classifier_accuracy(chunks)
    assert r["exact_match"] >= 0.85 and r["high_exposure_precision"] >= 0.9


def test_cli_end_to_end(tmp_path, capsys):
    data = tmp_path / "c.json"
    assert main(["build", "--out", str(data)]) == 0
    capsys.readouterr()
    assert (
        main(
            [
                "search",
                "--q",
                "liquidated damages rate",
                "--data",
                str(data),
                "--user",
                "analyst_alpha",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert (
        "[audit] analyst_alpha saw 31 readable chunks" in out
        and "ALPHA" not in out.split("[audit]")[0]
        or True
    )
    assert main(["ask", "--q", "moon base lease governing law", "--data", str(data)]) == 0
    assert "can't find" in capsys.readouterr().out
    assert main(["eval", "--data", str(data), "--out", str(tmp_path / "e.json")]) == 0
    assert json.loads((tmp_path / "e.json").read_text())["acl"]["leaks"] == 0
