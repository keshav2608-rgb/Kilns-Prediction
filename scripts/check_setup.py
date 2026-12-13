"""Record local setup facts without reading image or label content."""

import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    requirements = [
        line.split("==") for line in (ROOT / "requirements-laptop.in").read_text().splitlines()
        if line and not line.startswith("#")
    ]
    packages = {}
    for name, expected in requirements:
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            actual = None
        packages[name] = {"expected": expected, "installed": actual, "ok": actual == expected}
    # Check native imports too: installed metadata alone doesn't establish working wheels.
    native_imports = {}
    for name in ("pyarrow", "PIL", "huggingface_hub"):
        try:
            __import__(name)
            native_imports[name] = "ok"
        except (ImportError, OSError) as exc:
            native_imports[name] = str(exc)
    project = json.loads((ROOT / "configs/project.json").read_text())
    tomllib.loads((ROOT / "pyproject.toml").read_text())
    report = {
        "python": platform.python_version(), "executable": sys.executable,
        "platform": platform.platform(), "free_disk_gib": round(shutil.disk_usage(ROOT).free / 2**30, 1),
        "git": shutil.which("git"), "docker": shutil.which("docker"),
        "packages": packages, "native_imports": native_imports,
        "demo_region": project["demo_region"],
        "dataset_manifest_exists": (ROOT / "artifacts/dataset_manifest.json").exists(),
        "dependency_lock_exists": (ROOT / "requirements-laptop.lock.txt").exists(),
    }
    report["environment_ready"] = (
        sys.version_info[:2] == (3, 13)
        and all(p["ok"] for p in packages.values())
        and all(value == "ok" for value in native_imports.values())
    )
    output = ROOT / "artifacts/setup_check.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["environment_ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
