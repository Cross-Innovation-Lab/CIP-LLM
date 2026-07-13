"""CLI: generate N persona dossiers and write each as JSON.

Usage:
    python -m code.persona.generate --n 20 --seed-base 20260419000 --out-dir data/persona
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

# Allow `python code/persona/generate.py` as well as `python -m code.persona.generate`.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from code.common.logging_utils import configure_logging  # noqa: E402
from code.common.paths import LOGS_DIR, PERSONA_DIR  # noqa: E402
from code.persona.renderer import _band, render_dossier  # noqa: E402
from code.persona.sampler import sample_persona  # noqa: E402

log = logging.getLogger(__name__)

TraitAnxietyBand = str  # "low" | "moderate" | "high"
MAX_BAND_RESAMPLE = 10_000


def _trait_anxiety_targets(
    n: int,
    *,
    n_low: int,
    n_high: int,
    seed_base: int,
) -> list[TraitAnxietyBand]:
    n_moderate = n - n_low - n_high
    if n_moderate < 0:
        raise ValueError(f"n_low + n_high ({n_low + n_high}) exceeds n ({n})")
    targets: list[TraitAnxietyBand] = (
        ["low"] * n_low + ["high"] * n_high + ["moderate"] * n_moderate
    )
    rng = np.random.default_rng(seed_base + 99_999)
    rng.shuffle(targets)
    return targets


def _sample_persona_for_band(
    *,
    target_band: TraitAnxietyBand,
    pid: str,
    seed_start: int,
) -> tuple[object, int]:
    """Rejection resample on `trait_anxiety` band; other dims stay MVN-drawn per attempt."""
    for offset in range(MAX_BAND_RESAMPLE):
        seed = seed_start + offset
        persona = sample_persona(seed=seed, pid=pid)
        if _band(persona.numeric.trait_anxiety) == target_band:
            return persona, seed
    raise RuntimeError(
        f"could not draw persona {pid} with trait_anxiety band={target_band} "
        f"within {MAX_BAND_RESAMPLE} attempts (seed_start={seed_start})"
    )


def generate_one(seed: int, out_dir: Path, *, pid: str | None = None) -> Path:
    persona = sample_persona(seed=seed, pid=pid)
    sections, full = render_dossier(persona)
    persona.narrative_sections = sections
    persona.rendered_prompt = full
    payload = persona.to_json()
    path = out_dir / f"{persona.pid}.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    log.info("wrote %s (seed=%d)", path, seed)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate persona dossiers.")
    parser.add_argument("--n", type=int, default=20, help="Number of personas to generate.")
    parser.add_argument("--seed-base", type=int, default=20260419_000)
    parser.add_argument("--out-dir", type=Path, default=PERSONA_DIR)
    parser.add_argument("--log-dir", type=Path, default=LOGS_DIR)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing persona json files.",
    )
    parser.add_argument(
        "--n-low",
        type=int,
        default=0,
        help="Target count with trait_anxiety band=low (<3.5). Requires n_low+n_high <= n.",
    )
    parser.add_argument(
        "--n-high",
        type=int,
        default=0,
        help="Target count with trait_anxiety band=high (>=7). Requires n_low+n_high <= n.",
    )
    args = parser.parse_args()

    configure_logging("gen_personas", log_dir=args.log_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    stratify = args.n_low > 0 or args.n_high > 0
    targets: list[TraitAnxietyBand] | None = None
    if stratify:
        targets = _trait_anxiety_targets(
            args.n,
            n_low=args.n_low,
            n_high=args.n_high,
            seed_base=args.seed_base,
        )

    written = 0
    for i in range(args.n):
        pid = f"P{args.seed_base + i + 1:08d}"
        out_path = args.out_dir / f"{pid}.json"
        if out_path.exists() and not args.overwrite:
            log.info("skip existing %s", out_path)
            continue
        if stratify and targets is not None:
            persona, draw_seed = _sample_persona_for_band(
                target_band=targets[i],
                pid=pid,
                seed_start=args.seed_base + 1_000_000 + i * MAX_BAND_RESAMPLE,
            )
            sections, full = render_dossier(persona)
            persona.narrative_sections = sections
            persona.rendered_prompt = full
            with out_path.open("w", encoding="utf-8") as f:
                json.dump(persona.to_json(), f, ensure_ascii=False, indent=2)
            log.info(
                "wrote %s (draw_seed=%d, trait_anxiety=%.2f, band=%s)",
                out_path,
                draw_seed,
                persona.numeric.trait_anxiety,
                targets[i],
            )
        else:
            generate_one(seed=args.seed_base + i + 1, out_dir=args.out_dir, pid=pid)
        written += 1
    log.info("done: wrote %d personas under %s", written, args.out_dir)


if __name__ == "__main__":
    main()
