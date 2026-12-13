"""Download opaque source files with immutable revision and checksum provenance."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
REPO = "SustainabilityLabIITGN/SentinelKilnDB"


def verify_file(path: Path, expected_size: int, expected_sha256: str) -> str:
    if path.stat().st_size != expected_size:
        raise ValueError(f"Size mismatch: {path}")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected_sha256:
        raise ValueError(f"SHA256 mismatch: {path}")
    return digest


def download(revision: str | None = None) -> Path:
    # Import here so integrity tests and --help run without third-party packages.
    from huggingface_hub import HfApi, hf_hub_download

    manifest_path = ROOT / "artifacts/dataset_manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if revision is not None and revision != previous["revision"]:
            raise ValueError("Existing manifest pins a different revision; use a separate checkout.")
        revision = previous["revision"]
    api = HfApi()
    info = api.dataset_info(REPO, revision=revision or "main", files_metadata=True)
    if not re.fullmatch(r"[0-9a-f]{40}", info.sha or ""):
        raise ValueError("Hub did not return an immutable commit SHA.")
    files = [f for f in info.siblings if f.rfilename.endswith(".parquet")]
    if not files:
        raise ValueError("No Parquet source files listed; inspect the repository before proceeding.")
    source = ROOT / "data/raw/SentinelKilnDB" / info.sha
    manifest = {
        "repository": REPO,
        "revision": info.sha,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "license": "CC-BY-NC-4.0",
        "content_decoded": False,
        "files": [],
    }
    total = sum(f.size or 0 for f in files)
    print(f"Revision: {info.sha}; {len(files)} Parquet files; {total / 1e9:.2f} GB", flush=True)
    # Save the source card alongside the data; do not interpret its schema as verified.
    hf_hub_download(REPO, "README.md", repo_type="dataset", revision=info.sha, local_dir=source)
    for entry in sorted(files, key=lambda f: f.rfilename):
        if entry.lfs is None:
            raise ValueError(f"No source SHA256 for {entry.rfilename}; cannot verify integrity.")
        print(f"Downloading/verifying {entry.rfilename}", flush=True)
        path = Path(hf_hub_download(
            REPO, entry.rfilename, repo_type="dataset", revision=info.sha, local_dir=source,
        ))
        digest = verify_file(path, entry.size, entry.lfs.sha256)
        manifest["files"].append({
            "path": path.relative_to(ROOT).as_posix(),
            "bytes": entry.size,
            "sha256": digest,
        })
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = manifest_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(manifest_path)
    return manifest_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", help="Optional immutable dataset commit SHA")
    args = parser.parse_args()
    print(download(args.revision))
