"""Exercise output recording without loading inference models."""

import csv
import json
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from social_context import settings
from social_context.analysis import grouping
from social_context.outputs.prediction_exports import GP_FRAME_FIELDS
from social_context.runtime.frame_processing import gp_empty_view
from social_context.runtime.video_runner import (
    GPVideoRecorder,
    GPVideoRunOptions,
    gp_validate_video_settings,
)


class VideoRecorderTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory(prefix="video_recorder_test_")
        self.root = Path(temporary.name).resolve()
        self.addCleanup(temporary.cleanup)
        self.options = GPVideoRunOptions(
            video_path=self.root / "input.mp4",
            output_root=self.root / "outputs",
            start_seconds=0.0,
            end_seconds=None,
            frame_stride=1,
            max_frames=2,
            fps_override=None,
            save_video=True,
            stop_on_error=True,
        )
        self.snapshot = {
            name: value
            for module in (settings, grouping)
            for name, value in vars(module).items()
            if name.startswith("GP_")
        }
        self.snapshot.update(
            GP_CUSTOM_VALUE=3,
            GP_BODY_WORKER_SOURCE="excluded worker source",
            GP_FRAME_FIELDS=GP_FRAME_FIELDS,
            GP_UNSUPPORTED=np.array([1, 2]),
            unrelated="excluded non-setting",
        )
        self.info = {
            "path": str(self.options.video_path),
            "fps": 10.0,
            "reported_fps": 10.0,
            "frame_count_reported": 5,
            "width": 64,
            "height": 48,
        }
        self.writer = Mock()
        self.writer.isOpened.return_value = True
        self.patches = ExitStack()
        self.addCleanup(self.patches.close)
        self.patches.enter_context(
            patch("social_context.runtime.video_runner.cv2.VideoWriter", return_value=self.writer)
        )
        self.patches.enter_context(redirect_stdout(StringIO()))

    def _prediction(self, index: int, status: str = "ok") -> dict:
        prediction = gp_empty_view(index, index / 10, (48, 64))
        prediction["status"] = status
        prediction["scene"] = {
            "class_id": 0,
            "label": "classroom",
            "confidence": 0.91,
        }
        return prediction

    def _recorder(self, **changes: object) -> GPVideoRecorder:
        options = replace(self.options, **changes)
        return GPVideoRecorder(
            options=options,
            settings_snapshot=self.snapshot,
            device="cpu",
            gpu_name=None,
            video_info=self.info,
        )

    def _finish(self, recorder: GPVideoRecorder, **kwargs):
        return recorder.finish(
            normal_exit=kwargs.get("normal_exit", True),
            stop_reason=kwargs.get("stop_reason", "max_frames"),
            last_prediction=kwargs.get("last_prediction"),
            last_visuals=kwargs.get("last_visuals"),
            last_frame_bgr=kwargs.get("last_frame_bgr"),
        )

    def _read_outputs(self, recorder: GPVideoRecorder):
        run = recorder.last_run
        self.assertIsNotNone(run)
        manifest = json.loads(run["paths"]["manifest"].read_text())
        predictions = [
            json.loads(line)
            for line in run["paths"]["predictions"].read_text().splitlines()
        ]
        with run["paths"]["metrics"].open(newline="") as stream:
            metrics = list(csv.DictReader(stream))
        self.assertEqual(manifest, run["manifest"])
        self.assertEqual(len(predictions), manifest["frames_attempted"])
        self.assertEqual(len(metrics), manifest["frames_attempted"])
        return manifest, predictions, metrics

    def test_records_frames_predictions_and_manifest(self) -> None:
        recorder = self._recorder()
        for index in range(2):
            prediction = self._prediction(index)
            recorder.write_rendered_frame(np.zeros((48, 64, 3), np.uint8), prediction)
            recorder.write_prediction(prediction)
        result = self._finish(recorder)
        self.assertIs(result, recorder.last_run)
        manifest, predictions, metrics = self._read_outputs(recorder)
        self.assertTrue(manifest["completed"])
        self.assertEqual(manifest["frames_written"], 2)
        self.assertEqual([p["output_frame_index"] for p in predictions], [0, 1])
        self.assertEqual([p["frame_index"] for p in predictions], [0, 1])
        self.assertEqual([int(row["frame_index"]) for row in metrics], [0, 1])
        self.assertEqual(predictions[0]["scene"]["label"], "classroom")
        self.assertEqual(manifest["settings"]["GP_CUSTOM_VALUE"], 3)
        for excluded in (
            "GP_BODY_WORKER_SOURCE", "GP_FRAME_FIELDS", "GP_UNSUPPORTED", "unrelated",
        ):
            self.assertNotIn(excluded, manifest["settings"])
        self.assertEqual(self.writer.write.call_count, 2)
        self.writer.release.assert_called_once_with()

    def test_video_can_be_disabled_without_skipping_prediction_files(self) -> None:
        recorder = self._recorder(save_video=False)
        for index in range(2):
            prediction = self._prediction(index)
            recorder.write_rendered_frame(np.zeros((48, 64, 3), np.uint8), prediction)
            recorder.write_prediction(prediction)
        self._finish(recorder)
        manifest, predictions, _ = self._read_outputs(recorder)
        self.assertEqual(manifest["frames_written"], 0)
        self.assertTrue(all(p["output_frame_index"] is None for p in predictions))
        self.writer.assert_not_called()

    def test_changed_frame_dimensions_are_rejected(self) -> None:
        recorder = self._recorder()
        first = self._prediction(0)
        recorder.write_rendered_frame(np.zeros((48, 64, 3), np.uint8), first)
        with self.assertRaisesRegex(RuntimeError, "dimensions changed"):
            recorder.write_rendered_frame(np.zeros((48, 66, 3), np.uint8), self._prediction(1))
        self._finish(recorder, normal_exit=False, stop_reason="error: RuntimeError")
        self.assertEqual(recorder.last_run["manifest"]["frames_written"], 1)

    def test_writer_open_failure_is_reported(self) -> None:
        self.writer.isOpened.return_value = False
        recorder = self._recorder()
        with self.assertRaisesRegex(RuntimeError, "MP4 writer could not open"):
            recorder.write_rendered_frame(np.zeros((48, 64, 3), np.uint8), self._prediction(0))
        self._finish(recorder, normal_exit=False, stop_reason="error: RuntimeError")
        self.assertFalse(recorder.last_run["manifest"]["completed"])

    def test_no_frames_produces_incomplete_manifest(self) -> None:
        recorder = self._recorder()
        self._finish(recorder, stop_reason="eof_or_decode_end")
        manifest, predictions, _ = self._read_outputs(recorder)
        self.assertFalse(manifest["completed"])
        self.assertEqual(manifest["stop_reason"], "no_frames_selected_or_decoded")
        self.assertEqual(predictions, [])

    def test_validation_rejects_invalid_runtime_settings(self) -> None:
        for changes in (
            {"frame_stride": True}, {"frame_stride": 0}, {"max_frames": False},
            {"max_frames": 0}, {"start_seconds": float("nan")},
            {"start_seconds": -1.0}, {"end_seconds": 0.0},
        ):
            with self.subTest(options=changes), self.assertRaises(ValueError):
                gp_validate_video_settings(replace(self.options, **changes), self.snapshot)
        for name, value in (
            ("GP_TOPDOWN_X_LIMITS", (float("nan"), 10.0)),
            ("GP_TRACK_LOST_SECONDS", 0.0),
            ("GP_GROUP_HOLD_SECONDS", 2.0),
            ("GP_K_JUMP_RATIO", 1.0),
            ("GP_GROUP_FACING_DEG", 180.0),
        ):
            snapshot = dict(self.snapshot)
            snapshot[name] = value
            with self.subTest(setting=name), self.assertRaises(ValueError):
                gp_validate_video_settings(self.options, snapshot)


if __name__ == "__main__":
    unittest.main()
