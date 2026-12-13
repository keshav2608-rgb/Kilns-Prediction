"""Checks that prevent an augmentation comparison from changing its controls."""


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
