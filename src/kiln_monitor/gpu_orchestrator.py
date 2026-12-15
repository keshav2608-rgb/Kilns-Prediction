"""Autonomous free-tier GPU training orchestrator (Kaggle primary, Google Colab fallback).

Preserves existing project code, pinned GPU dependencies, and sealed Bihar
test isolation without ever persisting or exposing user credentials.
"""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

PINNED_GPU_PACKAGES = (
    "torch==2.8.0",
    "torchvision==0.23.0",
    "ultralytics==8.3.228",
    "numpy==2.2.6",
    "opencv-python==4.12.0.88",
)


def detect_kaggle_runtime(probe_api=True, runner=subprocess.run):
    """Detect Kaggle CLI, credential presence (boolean only), and API reachability."""
    cli_path = shutil.which("kaggle")
    cred_file = Path.home() / ".kaggle" / "kaggle.json"
    token_file = Path.home() / ".kaggle" / "access_token"
    env_creds = bool(
        os.environ.get("KAGGLE_API_TOKEN")
        or (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
    )
    has_credentials = cred_file.is_file() or token_file.is_file() or env_creds

    api_reachable = False
    quota_exhausted = False
    detail = "not_checked"
    if not cli_path:
        detail = "kaggle_cli_missing"
    elif not has_credentials:
        detail = "credentials_missing"
    elif probe_api:
        try:
            res = runner(
                [cli_path, "kernels", "list", "--mine", "--page-size", "1"],
                capture_output=True,
                text=True,
                timeout=15,
            )
            combined = f"{res.stdout}\n{res.stderr}".lower()
            if res.returncode == 0:
                api_reachable = True
                detail = "kaggle_api_ready"
            elif "quota" in combined or "429" in combined or "limit" in combined:
                quota_exhausted = True
                detail = "kaggle_quota_exhausted"
            else:
                detail = f"kaggle_api_error_exit_{res.returncode}"
        except Exception as exc:
            detail = f"kaggle_probe_failed:{type(exc).__name__}"

    return {
        "backend": "kaggle",
        "free_tier_only": True,
        "cli_available": bool(cli_path),
        "credentials_present": has_credentials,
        "api_reachable": api_reachable,
        "quota_exhausted": quota_exhausted,
        "ready": bool(cli_path and has_credentials and (api_reachable or not probe_api) and not quota_exhausted),
        "detail": detail,
    }


def detect_colab_runtime(colab_cuda_available=None):
    """Inspect local CUDA or browser-connected Colab fallback readiness."""
    if colab_cuda_available is None:
        try:
            import torch
            cuda = bool(torch.cuda.is_available())
        except Exception:
            cuda = False
        detail = "local_cuda_available" if cuda else "colab_mcp_cpu_or_unattached"
    else:
        cuda = bool(colab_cuda_available)
        detail = "colab_mcp_gpu_ready" if cuda else "colab_mcp_cpu_only_quota_or_runtime"

    return {
        "backend": "colab",
        "free_tier_only": True,
        "gpu_ready": cuda,
        "ready": cuda,
        "detail": detail,
    }


def select_training_backend(kaggle_status, colab_status):
    """Select preferred free-tier GPU runtime: Kaggle -> Colab -> staged dry-run."""
    if kaggle_status.get("ready"):
        return {
            "selected_backend": "kaggle",
            "fallback_used": False,
            "reason": "Kaggle free GPU runtime authenticated and preferred.",
        }
    if colab_status.get("ready"):
        return {
            "selected_backend": "colab",
            "fallback_used": True,
            "reason": f"Kaggle unavailable ({kaggle_status.get('detail')}); falling back to free Colab GPU.",
        }
    return {
        "selected_backend": "staged_offline",
        "fallback_used": True,
        "reason": (
            f"Neither Kaggle ({kaggle_status.get('detail')}) nor Colab ({colab_status.get('detail')}) "
            "has an active GPU right now; bundle staged cleanly for immediate launch once enabled."
        ),
    }


def diagnose_training_error(log_text, current_batch=32):
    """Classify runtime failures into recoverable adjustments vs fatal aborts."""
    lower = (log_text or "").lower()
    if "protected test" in lower or "checksum mismatch" in lower or "sealed" in lower:
        return {
            "recoverable": False,
            "cause": "integrity_or_holdout_guard",
            "action": "abort_without_retry",
            "next_batch": current_batch,
            "resume": False,
        }
    if "cuda out of memory" in lower or "cublas_status_alloc_failed" in lower or "out of memory" in lower:
        next_batch = max(4, int(current_batch) // 2)
        return {
            "recoverable": next_batch < int(current_batch) or int(current_batch) == 4,
            "cause": "cuda_oom",
            "action": f"reduce_batch_to_{next_batch}_and_resume",
            "next_batch": next_batch,
            "resume": True,
        }
    if "quota" in lower or "no cuda gpu" in lower or "maximum weekly" in lower:
        return {
            "recoverable": True,
            "cause": "gpu_quota_or_unavailable",
            "action": "switch_to_fallback_backend",
            "next_batch": current_batch,
            "resume": True,
        }
    if "no space left on device" in lower:
        return {
            "recoverable": True,
            "cause": "disk_space_exhausted",
            "action": "prune_pip_cache_and_resume",
            "next_batch": current_batch,
            "resume": True,
        }
    if "timed out" in lower or "sigterm" in lower or "keyboardinterrupt" in lower or "connection reset" in lower:
        return {
            "recoverable": True,
            "cause": "session_preemption_or_timeout",
            "action": "resume_from_last_checkpoint",
            "next_batch": current_batch,
            "resume": True,
        }
    return {
        "recoverable": False,
        "cause": "unclassified_error",
        "action": "inspect_logs_and_halt",
        "next_batch": current_batch,
        "resume": False,
    }


def _build_runner_script(root, experiment, seed, initial_batch):
    pkgs = " ".join(f'"{p}"' for p in PINNED_GPU_PACKAGES)
    run_exp_src = (Path(root) / "scripts" / "run_experiment.py").read_text(encoding="utf-8")
    aug_cfg_src = (Path(root) / "configs" / "experiments" / "augmentation_v1.json").read_text(encoding="utf-8")
    return f'''"""Self-healing GPU training wrapper for Kaggle/Colab free runtimes."""
import os, subprocess, sys
from pathlib import Path

ROOT = Path.cwd()
EXPERIMENT = {experiment!r}
SEED = {int(seed)}
BATCH = {int(initial_batch)}

def ensure_deps():
    try:
        import torch, ultralytics
        if torch.cuda.is_available() and ultralytics.__version__ == "8.3.228":
            return
    except ImportError:
        pass
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", {pkgs}])

def sync_project_files():
    (ROOT / "src" / "kiln_monitor").mkdir(parents=True, exist_ok=True)
    (ROOT / "src" / "kiln_monitor" / "__init__.py").write_text("", encoding="utf-8")
    (ROOT / "src" / "kiln_monitor" / "audit.py").write_text(
        'CLASSES = {{0: "CFCBK", 1: "FCBK", 2: "Zigzag"}}\\n', encoding="utf-8"
    )
    (ROOT / "scripts").mkdir(parents=True, exist_ok=True)
    (ROOT / "scripts" / "run_experiment.py").write_text({run_exp_src!r}, encoding="utf-8")
    (ROOT / "configs" / "experiments").mkdir(parents=True, exist_ok=True)
    (ROOT / "configs" / "experiments" / "augmentation_v1.json").write_text({aug_cfg_src!r}, encoding="utf-8")

def find_dev_archive():
    candidates = [ROOT / "artifacts" / "baseline" / "dataset.zip"]
    for base in (Path("/kaggle/input"), Path("/content")):
        if base.is_dir():
            candidates.extend(sorted(base.rglob("dataset.zip")))
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError("Could not locate development-only dataset.zip under workspace, /kaggle/input, or /content")

def main():
    sync_project_files()
    ensure_deps()
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU available")
    print("GPU:", torch.cuda.get_device_name(0))
    archive = find_dev_archive()
    out_dir = ROOT / "artifacts" / "experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    batch = BATCH
    for attempt in range(1, 4):
        cmd = [
            sys.executable, "scripts/run_experiment.py",
            "--experiment", EXPERIMENT,
            "--archive", str(archive),
            "--seed", str(SEED),
            "--work", str(out_dir),
        ]
        env = dict(os.environ, KILN_BATCH_OVERRIDE=str(batch))
        proc = subprocess.run(cmd, env=env, text=True)
        if proc.returncode == 0:
            print(f"Training succeeded on attempt {{attempt}} (batch={{batch}})")
            return
        batch = max(4, batch // 2)
        print(f"Retrying attempt {{attempt + 1}} with batch={{batch}}...")
    raise SystemExit(1)

if __name__ == "__main__":
    main()
'''


def prepare_kaggle_dataset_stage(root, kaggle_username_slug, dataset_slug="sentinelkilndb-dev-v2"):
    """Stage private development-only dataset metadata (never Bihar test) for one-time Kaggle upload."""
    root = Path(root)
    archive = root / "artifacts" / "baseline" / "dataset.zip"
    stage_dir = root / "artifacts" / "gpu_runs" / "kaggle_dataset"
    stage_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "title": "SentinelKilnDB Dev Split v2 (No Final Test)",
        "id": f"{kaggle_username_slug}/{dataset_slug}",
        "licenses": [{"name": "other"}],
    }
    (stage_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    staged_zip = stage_dir / "dataset.zip"
    if archive.is_file() and not staged_zip.exists():
        try:
            os.link(archive, staged_zip)
        except OSError:
            shutil.copy2(archive, staged_zip)
    return {
        "stage_dir": str(stage_dir),
        "dataset_id": f"{kaggle_username_slug}/{dataset_slug}",
        "archive_staged": staged_zip.is_file(),
    }


def prepare_training_bundle(
    root,
    experiment,
    seed=42,
    initial_batch=32,
    kaggle_username_slug="your-kaggle-username",
    dataset_sources=None,
    bundle_dir=None,
):
    """Create synchronized Kaggle kernel metadata + Colab fallback notebook (dev split only, zero credentials)."""
    root = Path(root)
    if bundle_dir is None:
        bundle_dir = root / "artifacts" / "gpu_runs" / f"{experiment}_seed{seed}"
    bundle_dir = Path(bundle_dir)
    kaggle_dir = bundle_dir / "kaggle_kernel"
    kaggle_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "id": f"{kaggle_username_slug}/kiln-monitor-{experiment}-seed{seed}".replace("_", "-"),
        "title": f"Kiln Monitor {experiment} seed{seed}",
        "code_file": "train_runner.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": list(dataset_sources or []),
        "competition_sources": [],
        "kernel_sources": [],
    }
    (kaggle_dir / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    runner_code = _build_runner_script(root, experiment, seed, initial_batch)
    (kaggle_dir / "train_runner.py").write_text(runner_code, encoding="utf-8")

    # Synchronized Colab fallback notebook using exact same pinned packages & experiment args
    colab_nb = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [f"# Colab Fallback Runner — `{experiment}` (seed={seed})\n", "Runs identically to Kaggle when Kaggle GPU quota is unavailable."],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [line + "\n" for line in runner_code.splitlines()],
            },
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    colab_nb_path = bundle_dir / "colab_fallback.ipynb"
    colab_nb_path.write_text(json.dumps(colab_nb, indent=2) + "\n", encoding="utf-8")
    return {"bundle_dir": str(bundle_dir), "kaggle_dir": str(kaggle_dir), "colab_notebook": str(colab_nb_path)}


def _resolve_kaggle_username(explicit=None):
    if explicit:
        return explicit.strip()
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"].strip()
    cred_file = Path.home() / ".kaggle" / "kaggle.json"
    if cred_file.is_file():
        try:
            data = json.loads(cred_file.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("username"):
                return str(data["username"]).strip()
        except Exception:
            pass
    return "your-kaggle-username"


def orchestrate_gpu_run(
    root,
    experiment,
    seed=42,
    execute=False,
    kaggle_username=None,
    accelerator="NvidiaTeslaT4",
    poll_interval_s=30,
    max_polls=40,
    kaggle_probe_fn=detect_kaggle_runtime,
    colab_probe_fn=detect_colab_runtime,
    subprocess_run=subprocess.run,
):
    """Detect free GPU runtime, stage synchronized bundle, optionally launch & pull results back."""
    root = Path(root)
    kaggle_st = kaggle_probe_fn(probe_api=True, runner=subprocess_run)
    colab_st = colab_probe_fn()
    decision = select_training_backend(kaggle_st, colab_st)
    resolved_user = _resolve_kaggle_username(kaggle_username)
    dataset_slug = f"{resolved_user}/sentinelkilndb-dev-v2"
    bundle = prepare_training_bundle(
        root,
        experiment=experiment,
        seed=seed,
        kaggle_username_slug=resolved_user,
        dataset_sources=[dataset_slug] if resolved_user != "your-kaggle-username" else [],
    )

    state = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "experiment": experiment,
        "seed": seed,
        "kaggle_status": kaggle_st,
        "colab_status": colab_st,
        "routing": decision,
        "bundle": bundle,
        "execution_status": "staged_only",
        "downloaded_to": None,
    }

    if execute and decision["selected_backend"] == "kaggle":
        if resolved_user == "your-kaggle-username":
            state["execution_status"] = "missing_kaggle_username"
            state["diagnosis"] = {
                "recoverable": True,
                "cause": "kaggle_username_required_for_kernel_slug",
                "action": "pass --kaggle-username <your_handle> or include username in ~/.kaggle/kaggle.json",
            }
        else:
            cli = shutil.which("kaggle")
            ds_check = subprocess_run([cli, "datasets", "status", dataset_slug], capture_output=True, text=True)
            if ds_check.returncode != 0:
                ds_stage = prepare_kaggle_dataset_stage(root, resolved_user)
                if ds_stage["archive_staged"]:
                    subprocess_run([cli, "datasets", "create", "-p", ds_stage["stage_dir"], "-q"], capture_output=True, text=True)
            push_cmd = [cli, "kernels", "push", "-p", bundle["kaggle_dir"], "--accelerator", accelerator]
            push = subprocess_run(push_cmd, capture_output=True, text=True)
            if push.returncode != 0:
                state["execution_status"] = "kaggle_push_failed"
                state["diagnosis"] = diagnose_training_error(push.stderr or push.stdout)
            else:
                kernel_id = json.loads((Path(bundle["kaggle_dir"]) / "kernel-metadata.json").read_text())["id"]
                for _ in range(max_polls):
                    st = subprocess_run([cli, "kernels", "status", kernel_id], capture_output=True, text=True)
                    out_low = (st.stdout + st.stderr).lower()
                    if "complete" in out_low:
                        target = root / "artifacts" / "experiments" / f"{experiment}_seed{seed}"
                        target.mkdir(parents=True, exist_ok=True)
                        subprocess_run([cli, "kernels", "output", kernel_id, "-p", str(target)], check=True)
                        state["execution_status"] = "completed_and_downloaded"
                        state["downloaded_to"] = str(target)
                        break
                    if "error" in out_low or "cancel" in out_low:
                        state["execution_status"] = "remote_error"
                        state["diagnosis"] = diagnose_training_error(st.stdout + st.stderr)
                        break
                    time.sleep(poll_interval_s)

    state_path = root / "artifacts" / "gpu_runs" / "orchestration_state.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    return state
