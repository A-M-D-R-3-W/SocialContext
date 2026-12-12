"""Manage the JointBDOE subprocess and its frame protocol."""

import atexit
import json
import os
import subprocess
import sys
from contextlib import suppress
from queue import Empty, Queue
from threading import Thread

import numpy as np

from settings import (
    GP_BODY_CONF,
    GP_BODY_IMGSZ,
    GP_BODY_NMS_IOU,
    GP_BODY_MAX_DETECTIONS,
    GP_BODY_TIMEOUT_SECONDS,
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
