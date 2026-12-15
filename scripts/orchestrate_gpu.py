"""CLI entry point for autonomous free-tier GPU orchestration (Kaggle -> Colab fallback)."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kiln_monitor.gpu_orchestrator import orchestrate_gpu_run  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment",
        choices=("input_512", "model_small", "imbalance_sampling", "alternative_yolov8"),
        default="input_512",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--kaggle-username", default=None, help="Kaggle account handle for kernel-metadata.json slug (or set in ~/.kaggle/kaggle.json).")
    parser.add_argument("--launch", action="store_true", help="Actually submit to Kaggle API when ready; default stages bundle & prints runtime diagnosis.")
    args = parser.parse_args()

    state = orchestrate_gpu_run(
        root=ROOT,
        experiment=args.experiment,
        seed=args.seed,
        execute=args.launch,
        kaggle_username=args.kaggle_username,
    )
    print(json.dumps(state, indent=2))


if __name__ == "__main__":
    main()
