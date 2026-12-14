"""Compare two complete local Ollama runner records without contacting a model."""

import argparse
import json
import math
import re
from pathlib import Path

if __package__:
    from .metrics import _p
else:  # Keep direct script invocation working.
    from metrics import _p


def _metric(value, lower, upper):
    if type(value) not in (int, float) or not lower <= value <= upper or not math.isfinite(value):
        raise ValueError("invalid accuracy or latency")
    return value


def _read(record):
    extras, timing = record["extras"], record["timing"]
    if "pairing" not in extras:
        raise ValueError("missing paired inputs, rerun both models with --pair-record")
    pairing, n = extras["pairing"], record["n_samples"]
    if record["error"] is not None or extras.get("error_count", 0) != 0:
        raise ValueError("run contains errors")
    counts = (n, pairing["expected"], timing["n"])
    if any(type(count) is not int or count < 1 or count != n for count in counts):
        raise ValueError("incomplete score or timing coverage")
    if not re.fullmatch("[0-9a-f]{64}", pairing["sha256"]):
        raise ValueError("invalid input fingerprint")
    if not record["model_tag"].strip() or not record["host"]["hostname"]:
        raise ValueError("missing model or host")
    accuracy = _metric(pairing["score"], 0, 1)
    p50 = _metric(timing["e2e_p50_ms"], 0, math.inf)
    if not p50 or round(accuracy, 4) != _metric(record["accuracy"], 0, 1):
        raise ValueError("zero latency or inconsistent rounded score")
    p95 = _metric(timing["e2e_p95_ms"], p50, math.inf)
    return {
        "model_tag": record["model_tag"],
        "score": accuracy,
        "e2e_p50_ms": p50,
        "e2e_p95_ms": p95,
    }


def _samples(record):
    """Check ordered coverage and reproduce the runner aggregates before pairing rows."""
    pairing = record["extras"]["pairing"]
    if "samples" not in pairing:
        return None  # Older paired records only have aggregates.
    rows = pairing["samples"]
    if not isinstance(rows, list) or len(rows) != record["n_samples"]:
        raise ValueError("incomplete paired sample coverage")
    for i, row in enumerate(rows, 1):
        if not isinstance(row, dict) or type(row.get("row")) is not int or row["row"] != i:
            raise ValueError("missing, repeated or out-of-order sample row")
        score = _metric(row.get("score"), 0, 1)
        if record["task"] != "entity_extraction" and score not in (0, 1):
            raise ValueError("classification scores must be binary")
        if not _metric(row.get("e2e_ms"), 0, math.inf):
            raise ValueError("sample latency must be positive")
    mean = sum(row["score"] for row in rows) / len(rows)
    if not math.isclose(mean, pairing["score"], rel_tol=1e-12):
        raise ValueError("sample scores disagree with aggregate score")
    times = sorted(row["e2e_ms"] for row in rows)
    for pct in (50, 95):
        if _p(times, pct) != record["timing"][f"e2e_p{pct}_ms"]:
            raise ValueError(f"sample timings disagree with p{pct}")
    return rows


def _changes(baseline, candidate):
    before, after = _samples(baseline), _samples(candidate)
    if before is None or after is None:
        return None
    improved, regressed, tail = [], [], []
    slower = 0
    for a, b in zip(before, after, strict=True):
        if a["score"] != b["score"]:
            changes = improved if b["score"] > a["score"] else regressed
            changes.append(
                {"row": a["row"], "baseline_score": a["score"], "candidate_score": b["score"]}
            )
        delta = b["e2e_ms"] - a["e2e_ms"]
        slower += int(delta > 0)
        if b["e2e_ms"] >= candidate["timing"]["e2e_p95_ms"]:
            tail.append(
                {
                    "row": a["row"],
                    "baseline_ms": a["e2e_ms"],
                    "candidate_ms": b["e2e_ms"],
                    "delta_ms": delta,
                }
            )
    return {
        "improved": improved,
        "regressed": regressed,
        "unchanged_count": len(before) - len(improved) - len(regressed),
        "slower_count": slower,
        "candidate_tail": sorted(tail, key=lambda row: -row["candidate_ms"])[:5],
    }


def compare(baseline, candidate):
    """Check experiment identity before comparing unrounded score and p50 wall time."""
    a, b = _read(baseline), _read(candidate)
    if a["model_tag"] == b["model_tag"]:
        raise ValueError("use different model tags")
    for key in ("task", "mode", "language", "host", "n_samples"):
        if baseline[key] != candidate[key]:
            raise ValueError(f"mismatched {key}")
    if baseline["extras"]["pairing"]["sha256"] != candidate["extras"]["pairing"]["sha256"]:
        raise ValueError("different inputs, labels, prompts or run settings")
    quality = b["score"] - a["score"]
    latency = b["e2e_p50_ms"] - a["e2e_p50_ms"]
    return {
        **{k: baseline[k] for k in ("task", "mode", "language", "n_samples")},
        "sha256": baseline["extras"]["pairing"]["sha256"],
        "baseline": a,
        "candidate": b,
        "score_delta": quality,
        "e2e_p50_delta_ms": latency,
        "e2e_p95_delta_ms": b["e2e_p95_ms"] - a["e2e_p95_ms"],
        "sample_changes": _changes(baseline, candidate),
        "pareto_improvement": quality >= 0 and latency <= 0 and (quality > 0 or latency < 0),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args(argv)
    try:
        rows = [json.loads(p.read_text(encoding="utf-8")) for p in (args.baseline, args.candidate)]
        print(json.dumps(compare(*rows), indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
        parser.error(f"cannot compare --pair-record files: {exc}")


if __name__ == "__main__":
    main()
