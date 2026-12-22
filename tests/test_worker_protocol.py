#!/usr/bin/env python3
"""Structured failure-path tests for the Python worker. No weights required."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "backend" / "stemline_worker.py"
PREFIX = "STEMLINE_EVENT "


def run_worker(request: dict) -> tuple[subprocess.CompletedProcess[str], list[dict]]:
    with tempfile.TemporaryDirectory(prefix="stemline-protocol-") as temp:
        request_path = Path(temp) / "request.json"
        request_path.write_text(json.dumps(request), encoding="utf-8")
        completed = subprocess.run(
            [sys.executable, str(WORKER), "--request", str(request_path)],
            text=True,
            capture_output=True,
            timeout=30,
            check=False,
        )
    events = [json.loads(line[len(PREFIX):]) for line in completed.stdout.splitlines() if line.startswith(PREFIX)]
    return completed, events


def base_request(job_dir: Path, model_type: str) -> dict:
    return {
        "jobId": "protocol-test",
        "jobDir": str(job_dir),
        "inputPath": str(job_dir / "missing-input.wav"),
        "configPath": str(job_dir / "missing-config.yaml"),
        "checkpointPath": str(job_dir / "missing-weights.ckpt"),
        "modelId": "test",
        "modelType": model_type,
    }


class WorkerProtocolTests(unittest.TestCase):
    def test_version_is_machine_readable(self) -> None:
        completed = subprocess.run(
            [sys.executable, str(WORKER), "--version"],
            text=True,
            capture_output=True,
            timeout=15,
            check=True,
        )
        data = json.loads(completed.stdout)
        self.assertEqual(data["workerVersion"], "0.3.0")
        self.assertIn("python", data)

    @unittest.skipUnless(platform.system() == "Darwin" and platform.machine() == "arm64", "MLX target only")
    def test_unsupported_architecture_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="stemline-protocol-") as temp:
            job_dir = Path(temp)
            completed, events = run_worker(base_request(job_dir, "mel_band_roformer"))
            self.assertNotEqual(completed.returncode, 0)
            errors = [event for event in events if event["type"] == "error"]
            self.assertEqual(len(errors), 1)
            self.assertIn("not enabled in this Stemline build", errors[0]["message"])
            self.assertTrue((job_dir / "error.json").is_file())
            self.assertFalse((job_dir / "manifest.json").exists())
            self.assertFalse(any(event["type"] == "complete" for event in events))

    @unittest.skipUnless(platform.system() == "Darwin" and platform.machine() == "arm64", "MLX target only")
    def test_missing_weights_has_structured_error(self) -> None:
        with tempfile.TemporaryDirectory(prefix="stemline-protocol-") as temp:
            job_dir = Path(temp)
            completed, events = run_worker(base_request(job_dir, "htdemucs"))
            self.assertNotEqual(completed.returncode, 0)
            errors = [event for event in events if event["type"] == "error"]
            self.assertEqual(len(errors), 1)
            self.assertIn("not found", errors[0]["message"].lower())
            self.assertTrue((job_dir / "error.json").is_file())
            self.assertFalse((job_dir / "manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
