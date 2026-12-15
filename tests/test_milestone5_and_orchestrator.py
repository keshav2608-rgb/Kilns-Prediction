import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kiln_monitor.app import create_app  # noqa: E402
from kiln_monitor.gpu_orchestrator import (  # noqa: E402
    detect_colab_runtime,
    detect_kaggle_runtime,
    diagnose_training_error,
    orchestrate_gpu_run,
    select_training_backend,
)


class Milestone5AndOrchestratorTests(unittest.TestCase):
    def test_backend_kiln_detail_receptors_verify_rules_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            with patch.dict(os.environ, {}, clear=True):
                client = TestClient(create_app(root=tmp_root))

                detail = client.get("/api/kilns/fixture-02")
                self.assertEqual(detail.status_code, 200)
                self.assertEqual(detail.json()["properties"]["class_name"], "Zigzag")
                self.assertEqual(client.get("/api/kilns/does-not-exist").status_code, 404)

                recs = client.get("/api/kilns/fixture-02/receptors?radius_m=2000")
                self.assertEqual(recs.status_code, 200)
                self.assertGreaterEqual(recs.json()["count"], 1)

                verify = client.patch(
                    "/api/kilns/fixture-02/verify",
                    json={"decision": "Human verified", "reviewer": "keshav", "notes": "Field confirmed chimney"},
                )
                self.assertEqual(verify.status_code, 200)
                self.assertEqual(verify.json()["feature"]["properties"]["assessment_state"], "Human verified")

                persisted = client.get("/api/kilns/fixture-02")
                self.assertEqual(persisted.json()["properties"]["assessment_state"], "Human verified")

                rule_upd = client.put(
                    "/api/rules",
                    json={"rule_id": "MOEFCC_GSR_143E_HABITATION_ORCHARD", "threshold_m": 850.0},
                )
                self.assertEqual(rule_upd.status_code, 200)
                hab = [r for r in rule_upd.json()["rules"] if r["rule_id"] == "MOEFCC_GSR_143E_HABITATION_ORCHARD"][0]
                self.assertEqual(hab["threshold_m"], 850.0)

                rep = client.get("/api/report")
                self.assertEqual(rep.status_code, 200)
                self.assertEqual(rep.json()["total_detections"], 3)
                self.assertIn("Human verified", rep.json()["by_assessment_state"])

    def test_gpu_routing_prefers_kaggle_and_falls_back_to_colab(self):
        kaggle_ready = {"backend": "kaggle", "ready": True, "detail": "kaggle_api_ready"}
        kaggle_quota = {"backend": "kaggle", "ready": False, "detail": "kaggle_quota_exhausted"}
        colab_ready = {"backend": "colab", "ready": True, "detail": "colab_mcp_gpu_ready"}
        colab_cpu = {"backend": "colab", "ready": False, "detail": "colab_mcp_cpu_only"}

        self.assertEqual(select_training_backend(kaggle_ready, colab_ready)["selected_backend"], "kaggle")
        fb = select_training_backend(kaggle_quota, colab_ready)
        self.assertEqual(fb["selected_backend"], "colab")
        self.assertTrue(fb["fallback_used"])
        self.assertEqual(select_training_backend(kaggle_quota, colab_cpu)["selected_backend"], "staged_offline")

    def test_error_diagnosis_and_mocked_kaggle_end_to_end_orchestration(self):
        oom = diagnose_training_error("RuntimeError: CUDA out of memory", current_batch=32)
        self.assertTrue(oom["recoverable"])
        self.assertEqual(oom["next_batch"], 16)
        self.assertTrue(oom["resume"])

        sealed = diagnose_training_error("Refusing to evaluate protected test Bihar split")
        self.assertFalse(sealed["recoverable"])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "scripts").mkdir()
            (tmp_path / "scripts" / "run_experiment.py").write_text("print('ok')\n", encoding="utf-8")
            (tmp_path / "configs" / "experiments").mkdir(parents=True)
            (tmp_path / "configs" / "experiments" / "augmentation_v1.json").write_text("{}\n", encoding="utf-8")
            calls = []

            def fake_subproc(cmd, **kwargs):
                calls.append(cmd)
                joined = " ".join(str(x) for x in cmd)
                if "datasets" in joined:
                    return subprocess.CompletedProcess(cmd, 0, stdout="ready", stderr="")
                if "status" in joined:
                    return subprocess.CompletedProcess(cmd, 0, stdout="status: complete", stderr="")
                return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

            with patch("kiln_monitor.gpu_orchestrator.shutil.which", return_value="kaggle"):
                state = orchestrate_gpu_run(
                    root=tmp_path,
                    experiment="input_512",
                    seed=42,
                    execute=True,
                    kaggle_username="keshav2608",
                    poll_interval_s=0,
                    max_polls=2,
                    kaggle_probe_fn=lambda **kw: {"backend": "kaggle", "ready": True, "detail": "kaggle_api_ready"},
                    colab_probe_fn=lambda: detect_colab_runtime(colab_cuda_available=False),
                    subprocess_run=fake_subproc,
                )
            self.assertEqual(state["routing"]["selected_backend"], "kaggle")
            self.assertEqual(state["execution_status"], "completed_and_downloaded")
            meta = json.loads((Path(state["bundle"]["kaggle_dir"]) / "kernel-metadata.json").read_text())
            self.assertEqual(meta["dataset_sources"], ["keshav2608/sentinelkilndb-dev-v2"])
            self.assertTrue((Path(state["bundle"]["kaggle_dir"]) / "kernel-metadata.json").is_file())
            self.assertTrue(Path(state["bundle"]["colab_notebook"]).is_file())
            self.assertTrue(any("output" in " ".join(str(c) for c in cmd) for cmd in calls))


if __name__ == "__main__":
    unittest.main()
