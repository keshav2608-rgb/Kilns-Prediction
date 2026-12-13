"""Run the Brick Kiln Compliance Monitor FastAPI server."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kiln_monitor.app import create_app


def main():
    try:
        import uvicorn
    except ImportError as exc:
        raise RuntimeError(
            "uvicorn is not installed. Run pip install -r requirements-app.in in PowerShell."
        ) from exc
    uvicorn.run(create_app(root=ROOT), host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
