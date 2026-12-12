"""Manage the JointBDOE subprocess and its frame protocol."""

import atexit
import hashlib
import json
import os
import subprocess
import sys
from contextlib import suppress
from pathlib import Path
from queue import Empty, Queue
from threading import Thread

import numpy as np

from body_orientation_worker_source import GP_BODY_WORKER_SOURCE
from settings import (
    GP_BODY_CONF,
    GP_BODY_IMGSZ,
    GP_BODY_NMS_IOU,
    GP_BODY_MAX_DETECTIONS,
    GP_BODY_TIMEOUT_SECONDS,
    GP_BODY_ARROW_HEIGHT_FRACTION,
    GP_BODY_CONE_WIDTH_DEG,
    GP_BODY_ENABLED,
    GP_BODY_HF_REVISION,
    GP_BODY_MATCH_IOU,
    GP_BODY_MATCH_MARGIN,
    GP_BODY_REPO_COMMIT,
    GP_BODY_WEIGHTS_FILENAME,
    GP_BODY_WEIGHTS_SHA256,
)


class GPBodyOrientationWorker:
    def __init__(self, repo, weights, script, *, device, half):
        self._closed = False
        self.responses = Queue()
        command = [
            sys.executable, "-u", str(script), "--repo", str(repo), "--weights", str(weights),
            "--imgsz", str(GP_BODY_IMGSZ),
            "--device", device,
        ]
        if half:
            command.append("--half")
        self.process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            cwd=repo, env={**os.environ, "MPLBACKEND": "Agg"},
        )
        self.reader = Thread(target=self._read_responses, daemon=True)
        self.reader.start()
        try:
            self._receive()
        except BaseException:
            self.close()
            raise
        atexit.register(self.close)

    def _read_responses(self) -> None:
        # A blocking reader thread works with subprocess pipes on Windows and Linux.
        try:
            for line in self.process.stdout:
                self.responses.put(line)
        finally:
            self.responses.put(b"")

    def _receive(self) -> dict:
        try:
            line = self.responses.get(timeout=GP_BODY_TIMEOUT_SECONDS)
        except Empty as error:
            raise RuntimeError("JointBDOE worker timed out.") from error
        if not line:
            raise RuntimeError("JointBDOE worker exited without a response.")
        response = json.loads(line)
        if "error" in response:
            raise RuntimeError(f"JointBDOE failed:\n{response['error']}")
        return response

    def predict(self, bgr):
        if self.process.poll() is not None:
            raise RuntimeError("JointBDOE worker has stopped. Restart the pipeline.")
        image = np.ascontiguousarray(bgr, dtype=np.uint8)
        request = {
            "shape_hw": list(image.shape[:2]),
            "conf": GP_BODY_CONF,
            "nms_iou": GP_BODY_NMS_IOU,
            "max_det": GP_BODY_MAX_DETECTIONS,
        }
        try:
            stdin = self.process.stdin
            stdin.write((json.dumps(request) + "\n").encode())
            stdin.write(image.tobytes())
            stdin.flush()
            return self._receive()["detections"]
        except BaseException:
            self.close()
            raise

    def close(self):
        if self._closed:
            return
        self._closed = True
        process = self.process
        with suppress(OSError):
            process.stdin.close()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        finally:
            self.reader.join(timeout=2)
            process.stdout.close()
            atexit.unregister(self.close)


def gp_setup_body_orientation(cache_dir, *, device, half):
    if not GP_BODY_ENABLED:
        return None

    from huggingface_hub import hf_hub_download

    if (GP_BODY_IMGSZ < 128 or not 0 <= GP_BODY_CONF <= 1
            or not 0 <= GP_BODY_NMS_IOU <= 1 or not 0 <= GP_BODY_MATCH_IOU <= 1
            or GP_BODY_MATCH_MARGIN < 0 or GP_BODY_MAX_DETECTIONS < 1
            or GP_BODY_ARROW_HEIGHT_FRACTION <= 0 or not 0 <= GP_BODY_CONE_WIDTH_DEG <= 180):
        raise ValueError("Invalid GP_BODY_* settings.")

    repo = cache_dir / ("source_" + GP_BODY_REPO_COMMIT[:10])
    if not (repo / "models/yolo.py").is_file():
        repo.mkdir(parents=True, exist_ok=True)
        subprocess.check_call(["git", "init", "-q", str(repo)])
        subprocess.check_call([
            "git", "-C", str(repo), "fetch", "-q", "--depth", "1",
            "https://github.com/hnuzhy/JointBDOE.git", GP_BODY_REPO_COMMIT,
        ])
        subprocess.check_call(["git", "-C", str(repo), "checkout", "-q", "--detach", "FETCH_HEAD"])
    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if commit != GP_BODY_REPO_COMMIT:
        raise RuntimeError("JointBDOE cache does not match the pinned source revision.")

    weights = Path(hf_hub_download(
        repo_id="HoyerChou/JointBDOE", filename=GP_BODY_WEIGHTS_FILENAME, revision=GP_BODY_HF_REVISION,
    ))
    with weights.open("rb") as source:
        checksum = hashlib.sha256()
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(chunk)
        digest = checksum.hexdigest()
    if digest != GP_BODY_WEIGHTS_SHA256:
        raise RuntimeError("JointBDOE checkpoint SHA256 mismatch; refusing to load it.")
    script = cache_dir / "gp_jointbdoe_worker.py"
    script.write_text(GP_BODY_WORKER_SOURCE, encoding="utf-8")
    return GPBodyOrientationWorker(repo, weights, script, device=device, half=half)
