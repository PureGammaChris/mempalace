"""Offline paired Ollama checks with real prompts and fake model responses."""

import json
import sys
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

# tests/benchmarks shadows the top-level namespace during pytest collection.
_BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"
with patch.object(sys, "path", [str(_BENCHMARKS), *sys.path]):
    from model_eval import compare, runner


@pytest.fixture
def record(monkeypatch):
    monkeypatch.setattr(runner, "gather_host_info", lambda: runner.HostInfo(hostname="fixture"))
    monkeypatch.setattr(runner, "get_provider", Mock())
    monkeypatch.setattr(runner, "VRAMPoller", Mock(return_value=Mock(stop=lambda: 0)))
    monkeypatch.setattr(runner, "vram_resident_mb", lambda *a, **kw: 0)

    def run(tag, *, ms=10, replies=None, **options):
        def result(text, elapsed):
            answer = runner.LLMResponse(text, tag, "ollama", {})
            return answer, runner.TimingSample(elapsed, 1, 0, 0, 0), None

        classify = Mock(return_value=result("command", ms))
        if replies is not None:
            classify.side_effect = [result(*reply) for reply in replies]
        monkeypatch.setattr(runner, "_classify_with_timing", classify)
        settings = dict(
            task="calibration",
            mode="default",
            dataset_dir=Path(runner.__file__).parent / "datasets",
            n_samples=2,
            num_ctx=4096,
            pair_record=True,
        )
        return runner._result_to_dict(runner.run(tag, **(settings | options)))

    return run


def test_pair_report(record, tmp_path, capsys):
    a, b = record("prior"), record("candidate", ms=8)
    files = [tmp_path / "prior.json", tmp_path / "candidate.json"]
    for path, row in zip(files, (a, b)):
        path.write_text(json.dumps(row))
    compare.main([str(p) for p in files])
    report = json.loads(capsys.readouterr().out)
    assert report["pareto_improvement"]
    assert report["score_delta"] == 0
    assert report["e2e_p50_delta_ms"] == -2
    assert not compare.compare(a, record("other"))["pareto_improvement"]
    b = record("candidate", replies=[("greeting", 8), ("greeting", 8)])
    assert not compare.compare(a, b)["pareto_improvement"]
    assert "pairing" not in record("default", pair_record=False)["extras"]


def test_inputs_and_settings_must_match(record, monkeypatch):
    a = record("a")
    for setting in ({"warmup": 2}, {"num_ctx": 8192}, {"language": "zh"}, {"n_samples": 1}):
        with pytest.raises(ValueError):
            compare.compare(a, record("b", **setting))
    monkeypatch.setattr(runner.cal_prompts, "SYSTEM", "changed")
    with pytest.raises(ValueError, match="different inputs"):
        compare.compare(a, record("b"))


def test_incomplete_or_invalid_runs(record):
    a, b = record("a"), record("b")
    for key, value in [
        ("task", "entity_extraction"),
        ("mode", "open"),
        ("model_tag", "a"),
        ("host", {"hostname": "other"}),
        ("error", "warmup failed"),
        ("n_samples", 1),
        ("extras", dict(b["extras"], error_count=1)),
        ("timing", dict(b["timing"], n=1)),
        ("timing", dict(b["timing"], e2e_p50_ms=float("nan"))),
    ]:
        with pytest.raises(ValueError):
            compare.compare(a, dict(b, **{key: value}))
    old = deepcopy(a)
    del old["extras"]["pairing"]
    with pytest.raises(ValueError, match="--pair-record"):
        compare.compare(old, b)
    shorter = deepcopy(b)
    shorter["n_samples"] = shorter["timing"]["n"] = shorter["extras"]["pairing"]["expected"] = 1
    with pytest.raises(ValueError, match="n_samples"):
        compare.compare(a, shorter)
    shorter["timing"]["n"] = True
    with pytest.raises(ValueError, match="coverage"):
        compare.compare(a, shorter)


def test_no_implicit_cloud_or_embedding_calls(record):
    for tag, opts in [
        ("x:cloud", {}),
        ("x:7b-cloud", {}),
        ("x", {"llm_provider": "openai-compat"}),
        ("x", {"endpoint": "https://example.org"}),
        ("x", {"task": "memory_extraction"}),
    ]:
        with pytest.raises(ValueError):
            record(tag, **opts)
    runner.get_provider.assert_not_called()


@pytest.mark.parametrize(
    ("task", "mode"),
    [
        ("calibration", "default"),
        ("room_classification", "closed"),
        ("entity_extraction", "default"),
    ],
)
def test_chinese_fixtures(record, task, mode):
    opts = dict(task=task, mode=mode, language="zh", n_samples=None)
    report = compare.compare(record("a", **opts), record("b", **opts))
    assert report["language"] == "zh"
    assert report["n_samples"] > 0


def test_reordered_labels_rejected_before_inference(record, monkeypatch):
    load = runner.load_jsonl

    def mismatched(path):
        rows = load(path)
        return rows[::-1] if path.name == "labels.jsonl" else rows

    monkeypatch.setattr(runner, "load_jsonl", mismatched)
    with pytest.raises(ValueError, match="sample IDs"):
        record("a")
    runner.get_provider.assert_not_called()


def test_p50_gain_can_hide_a_regression_and_a_tail_slowdown(record):
    a = record("base", n_samples=3)
    b = record(
        "candidate", n_samples=3, replies=[("greeting", 8), ("question", 8), ("private answer", 90)]
    )
    report = compare.compare(a, b)
    assert report["pareto_improvement"]
    assert report["score_delta"] == 0
    assert report["e2e_p50_delta_ms"] == -2
    assert report["e2e_p95_delta_ms"] == 80
    assert report["sample_changes"] == {
        "improved": [{"row": 2, "baseline_score": 0, "candidate_score": 1}],
        "regressed": [{"row": 1, "baseline_score": 1, "candidate_score": 0}],
        "unchanged_count": 1,
        "slower_count": 1,
        "candidate_tail": [{"row": 3, "baseline_ms": 10, "candidate_ms": 90, "delta_ms": 80}],
    }
    assert all(set(row) == {"row", "score", "e2e_ms"} for row in b["extras"]["pairing"]["samples"])
    for text in ("private answer", "cal_001", "greeting"):
        assert text not in json.dumps([a, b, report])


def test_entity_score_keeps_fractional_f1(record):
    opts = dict(task="entity_extraction", n_samples=1)
    a = record("base", **opts)
    predicted = '{"entities":[{"name":"Aria","type":"person"}]}'
    b = record("candidate", replies=[(predicted, 10)], **opts)
    report = compare.compare(a, b)
    improvement = report["sample_changes"]["improved"][0]
    assert improvement["candidate_score"] == pytest.approx(0.2)
    assert "Aria" not in json.dumps([b, report])


def test_legacy_pairs_remain_aggregate_only(record):
    a, b = record("base"), record("candidate", ms=9)
    del a["extras"]["pairing"]["samples"]
    assert compare.compare(a, b)["sample_changes"] is None
    del b["extras"]["pairing"]["samples"]
    report = compare.compare(a, b)
    assert report["sample_changes"] is None
    assert report["e2e_p95_delta_ms"] == -1


def test_invalid_or_inconsistent_detail_rejected(record):
    a, b = record("base"), record("candidate")
    samples = b["extras"]["pairing"]["samples"]
    for key, value in [
        ("row", 2),
        ("row", True),
        ("score", 0),
        ("score", 0.5),
        ("score", True),
        ("e2e_ms", 0),
        ("e2e_ms", float("nan")),
        ("e2e_ms", 9),
        ("e2e_ms", 11),
    ]:
        modified = deepcopy(b)
        modified["extras"]["pairing"]["samples"][0][key] = value
        with pytest.raises(ValueError):
            compare.compare(a, modified)
    for invalid in (None, samples[:1], samples[::-1]):
        b["extras"]["pairing"]["samples"] = invalid
        with pytest.raises(ValueError):
            compare.compare(a, b)


def test_partial_scoring_failure_never_pairs_misaligned_rows(record, monkeypatch):
    monkeypatch.setattr(
        runner, "_score_one", Mock(side_effect=[ValueError("private excerpt"), {"correct": True}])
    )
    result = record("failed")
    assert result["extras"]["error_count"] == 1
    assert "samples" not in result["extras"]["pairing"]
    assert "private excerpt" not in json.dumps(result)


def test_warmup_failure_keeps_backend_detail_out_of_paired_records(record):
    runner.get_provider.return_value.classify.side_effect = runner.LLMError("private excerpt")
    assert record("failed")["error"] == "Warmup failed"
    assert "private excerpt" in record("default", pair_record=False)["error"]


def test_tied_tail_is_bounded_and_in_input_order(record):
    report = compare.compare(record("base", n_samples=6), record("candidate", n_samples=6))
    changes = report["sample_changes"]
    assert changes["slower_count"] == 0
    assert [row["row"] for row in changes["candidate_tail"]] == [1, 2, 3, 4, 5]
