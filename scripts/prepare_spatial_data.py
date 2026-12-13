"""Fetch pinned research boundaries and generate guarded candidate state splits."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from kiln_monitor.spatial_split import build_splits


def validate_boundary(path, config):
    with path.open("rb") as stream:
        if stream.read(80).startswith(b"version https://git-lfs.github.com/spec/"):
            raise ValueError("Received a Git LFS pointer, not boundary data")
        stream.seek(0)
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if path.stat().st_size != config["boundary_expected_bytes"]:
        raise ValueError("Boundary byte count differs from published LFS object")
    if digest != config["boundary_expected_sha256"]:
        raise ValueError("Boundary SHA256 differs from pinned published LFS object")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("type") != "FeatureCollection" or len(data.get("features", [])) != 36:
        raise ValueError("Unexpected boundary structure; expected 36 GeoJSON features")
    return digest


def download_boundary(config, destination):
    temporary = destination.with_suffix(".part")
    failures = []
    for url in [config["boundary_url"], *config.get("boundary_fallback_urls", [])]:
        print(f"Downloading boundary data from {url}", flush=True)
        request = urllib.request.Request(url, headers={
            "User-Agent": "BrickKilnComplianceMonitor/0.1 (noncommercial research)",
            "Accept": "application/geo+json, application/json, application/octet-stream",
        })
        try:
            with urllib.request.urlopen(request, timeout=30) as response, temporary.open("wb") as stream:
                shutil.copyfileobj(response, stream, length=1024*1024)
            validate_boundary(temporary, config)
            temporary.replace(destination)
            return url
        except (urllib.error.URLError, OSError, ValueError) as exc:
            reason = f"HTTP {exc.code}" if isinstance(exc, urllib.error.HTTPError) else str(exc)
            failures.append(f"{url}: {reason}")
            print(f"Source failed: {reason}", flush=True)
            temporary.unlink(missing_ok=True)
    raise RuntimeError("No verified boundary file downloaded. No split was generated.\n" + "\n".join(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boundaries", type=Path, help="Existing GeoJSON instead of a network download")
    parser.add_argument("--config", type=Path, default=ROOT/"configs/spatial_split.json")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.boundaries:
        boundary_path = args.boundaries.resolve()
        validate_boundary(boundary_path, config)
    else:
        folder = ROOT/"data/raw/boundaries"/config["boundary_snapshot"]
        folder.mkdir(parents=True, exist_ok=True)
        boundary_path = folder/"india_adm1.geojson"
        source_url = None
        if not boundary_path.exists():
            source_url = download_boundary(config, boundary_path)
        digest = validate_boundary(boundary_path, config)
        provenance_path = folder/"provenance.json"
        if provenance_path.exists():
            previous = json.loads(provenance_path.read_text(encoding="utf-8"))
            if previous["sha256"] != digest:
                raise ValueError("Boundary file differs from its recorded hash; preserve and investigate it.")
            source_url = source_url or previous["url"]
        provenance_path.write_text(json.dumps({
            "url": source_url or "existing local file; download URL not recorded", "snapshot": config["boundary_snapshot"],
            "source": config["boundary_source"], "license": config["boundary_license"],
            "metadata_year": config["boundary_metadata_year"], "sha256": digest,
            "checksum_source": config["boundary_checksum_source"],
            "note": "Verified against published Git LFS SHA256 and byte count",
        }, indent=2)+"\n", encoding="utf-8")
    build_splits(ROOT, boundary_path, args.config)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, ValueError) as exc:
        print(f"Spatial preparation stopped: {exc}", file=sys.stderr)
        raise SystemExit(1) from None
