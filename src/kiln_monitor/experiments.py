"""Checks that prevent an augmentation comparison from changing its controls, plus Exp B/C helpers."""

import random

import numpy as np


def verify_baseline_arguments(saved, fixed):
    # Model identity is checked separately by the initial checkpoint SHA256;
    # the trainer stores a machine-specific model path in args.yaml.
    differences = {
        key: {"baseline": saved.get(key), "required": expected}
        for key, expected in fixed.items()
        if key != "model" and (key not in saved or saved[key] != expected)
    }
    if differences:
        raise ValueError(f"Baseline controls differ; do not run the comparison: {differences}")
    return True


def build_few_shot_adaptation_split(index_rows, target_state="IN-GJ", shots=50, seed=42, forbidden_states=("IN-BR",)):
    """Split a target dev state into disjoint few-shot adaptation vs evaluation tiles (Experiment B)."""
    if target_state in forbidden_states:
        raise ValueError(f"State '{target_state}' is sealed/forbidden for adaptation experiments")
    if shots <= 0:
        raise ValueError("shots must be positive")
    pool = [row["image_name"] for row in index_rows if row.get("state_iso") == target_state]
    if len(pool) <= shots:
        raise ValueError(f"Need more than {shots} tiles in {target_state}, found {len(pool)}")
    shuffled = sorted(pool)
    random.Random(seed).shuffle(shuffled)
    adapt = sorted(shuffled[:shots])
    eval_tiles = sorted(shuffled[shots:])
    return {
        "target_state": target_state,
        "seed": seed,
        "shots": shots,
        "adaptation_train": adapt,
        "adaptation_eval": eval_tiles,
    }


def build_multispectral_modalities(cube_chw, band_names=("B04", "B03", "B02", "B08", "B11", "B12")):
    """Extract aligned RGB (3ch), RGB+NIR (4ch), and RGB+NIR+SWIR (6ch) tensors (Experiment C)."""
    arr = np.asarray(cube_chw, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[0] != len(band_names):
        raise ValueError(f"Expected ({len(band_names)}, H, W) cube matching {band_names}, got {arr.shape}")
    idx = {name: i for i, name in enumerate(band_names)}
    required = ("B04", "B03", "B02", "B08", "B11", "B12")
    missing = [b for b in required if b not in idx]
    if missing:
        raise ValueError(f"Missing required Sentinel-2 bands for Experiment C: {missing}")
    return {
        "rgb": arr[[idx["B04"], idx["B03"], idx["B02"]]],
        "rgb_nir": arr[[idx["B04"], idx["B03"], idx["B02"], idx["B08"]]],
        "multispectral_6ch": arr[[idx["B04"], idx["B03"], idx["B02"], idx["B08"], idx["B11"], idx["B12"]]],
    }
