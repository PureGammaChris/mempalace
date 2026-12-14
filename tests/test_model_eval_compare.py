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

    def run(tag, *, ms=10, **options):
        answer = runner.LLMResponse("command", tag, "ollama", {})
        result = (answer, runner.TimingSample(ms, 1, 0, 0, 0), None)
        monkeypatch.setattr(runner, "_classify_with_timing", Mock(return_value=result))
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
    b["accuracy"] = b["extras"]["pairing"]["score"] = 0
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
