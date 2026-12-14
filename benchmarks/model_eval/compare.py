"""Compare two complete local Ollama runner records without contacting a model."""

import argparse
import json
import math
import re
from pathlib import Path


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
    return {"model_tag": record["model_tag"], "score": accuracy, "e2e_p50_ms": p50}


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
