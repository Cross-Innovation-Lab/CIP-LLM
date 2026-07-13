"""Verify persona pool integrity: count, uniqueness, distribution summary."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from code.common.paths import LOGS_DIR, PERSONA_DIR  # noqa: E402

FINGERPRINT_KEYS = (
    "trait_anxiety",
    "state_anxiety_stai_s",
    "worry_proneness",
    "interoceptive_awareness",
    "baseline_arousal",
)

EXPECTED = {
    "trait_anxiety": {"mu": 4.5, "sigma": 1.6, "label": "STAI-T proxy (1-10)"},
    "state_anxiety_stai_s": {"mu": 40.0, "sigma": 10.0, "label": "STAI-S (20-80)"},
}


def _fingerprint(numeric: dict) -> tuple:
    return tuple(
        round(float(numeric.get(k, 0)), 2) if k != "state_anxiety_stai_s" else int(numeric.get(k, 0))
        for k in FINGERPRINT_KEYS
    )


def verify_pool(
    persona_dir: Path,
    *,
    expected_count: int | None = None,
) -> dict:
    files = sorted(persona_dir.glob("P*.json"))
    errors: list[str] = []
    pids: list[str] = []
    seeds: list[int] = []
    fingerprints: dict[tuple, list[str]] = defaultdict(list)
    trait_vals: list[float] = []
    stai_s_vals: list[int] = []

    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        pid = data.get("pid", path.stem)
        pids.append(pid)
        seed = data.get("seed")
        if seed is not None:
            seeds.append(int(seed))
        numeric = data.get("numeric", {})
        fp = _fingerprint(numeric)
        fingerprints[fp].append(pid)
        trait_vals.append(float(numeric.get("trait_anxiety", 0)))
        stai_s_vals.append(int(numeric.get("state_anxiety_stai_s", 0)))

    if expected_count is not None and len(files) != expected_count:
        errors.append(f"count mismatch: expected {expected_count}, found {len(files)}")

    if len(pids) != len(set(pids)):
        errors.append("duplicate pid values in JSON payloads")

    if len(seeds) != len(set(seeds)):
        dup_seeds = {s for s in seeds if seeds.count(s) > 1}
        errors.append(f"duplicate seeds: {sorted(dup_seeds)}")

    dup_fps = {fp: names for fp, names in fingerprints.items() if len(names) > 1}
    if dup_fps:
        for fp, names in sorted(dup_fps.items(), key=lambda x: x[1][0]):
            errors.append(f"duplicate numeric fingerprint {fp}: {names}")

    summary = {
        "verified_at": datetime.now(timezone.utc).isoformat(),
        "persona_dir": str(persona_dir),
        "count": len(files),
        "pid_min": min(pids) if pids else None,
        "pid_max": max(pids) if pids else None,
        "distributions": {
            "trait_anxiety": {
                **EXPECTED["trait_anxiety"],
                "mean": round(float(np.mean(trait_vals)), 3) if trait_vals else None,
                "std": round(float(np.std(trait_vals)), 3) if trait_vals else None,
                "min": round(float(min(trait_vals)), 2) if trait_vals else None,
                "max": round(float(max(trait_vals)), 2) if trait_vals else None,
            },
            "state_anxiety_stai_s": {
                **EXPECTED["state_anxiety_stai_s"],
                "mean": round(float(np.mean(stai_s_vals)), 3) if stai_s_vals else None,
                "std": round(float(np.std(stai_s_vals)), 3) if stai_s_vals else None,
                "min": int(min(stai_s_vals)) if stai_s_vals else None,
                "max": int(max(stai_s_vals)) if stai_s_vals else None,
            },
        },
        "ok": len(errors) == 0,
        "errors": errors,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify persona pool integrity.")
    parser.add_argument("--persona-dir", type=Path, default=PERSONA_DIR)
    parser.add_argument("--expected-count", type=int, default=None)
    parser.add_argument("--log-dir", type=Path, default=LOGS_DIR)
    parser.add_argument("--out", type=Path, default=None, help="Write JSON summary to this path.")
    args = parser.parse_args()

    args.log_dir.mkdir(parents=True, exist_ok=True)
    summary = verify_pool(args.persona_dir, expected_count=args.expected_count)

    out_path = args.out
    if out_path is None:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        out_path = args.log_dir / f"persona_pool_verify_{ts}.json"

    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"persona count: {summary['count']}")
    print(f"trait_anxiety: mean={summary['distributions']['trait_anxiety']['mean']} "
          f"std={summary['distributions']['trait_anxiety']['std']}")
    print(f"state_anxiety_stai_s: mean={summary['distributions']['state_anxiety_stai_s']['mean']} "
          f"std={summary['distributions']['state_anxiety_stai_s']['std']}")
    print(f"summary written to {out_path}")

    if not summary["ok"]:
        for err in summary["errors"]:
            print(f"ERROR: {err}", file=sys.stderr)
        sys.exit(1)

    print("verify_pool: OK")


if __name__ == "__main__":
    main()
