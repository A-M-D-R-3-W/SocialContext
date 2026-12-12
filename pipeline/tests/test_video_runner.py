"""Exercise video orchestration without loading inference models."""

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

from social_context.analysis import grouping
from social_context import settings
from social_context.runtime import video_runner
from social_context.runtime.frame_processing import gp_empty_view
from social_context.outputs.prediction_exports import GP_FRAME_FIELDS
from social_context.runtime.video_runner import GPVideoRunner, GPVideoRunOptions, gp_validate_video_settings


class VideoRunnerTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory(prefix="video_runner_test_")
        self.root = Path(temporary.name).resolve()
        self.assertEqual(self.root.parent, Path(tempfile.gettempdir()).resolve())
        self.assertTrue(self.root.name.startswith("video_runner_test_"))
        self.addCleanup(temporary.cleanup)
        self.options = GPVideoRunOptions(
            video_path=self.root / "input.mp4",
            output_root=self.root / "outputs",
            start_seconds=0.0,
            end_seconds=None,
            frame_stride=1,
            max_frames=None,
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
        self.frames = [np.full((48, 64, 3), index, np.uint8) for index in range(5)]
        self.info = {
            "path": str(self.options.video_path),
            "fps": 10.0,
            "reported_fps": 10.0,
            "frame_count_reported": 5,
            "width": 64,
            "height": 48,
        }
        self.capture = Mock()
        self.capture.isOpened.return_value = True
        self.capture.read.side_effect = [
            (True, frame.copy()) for frame in self.frames
        ] + [(False, None)]
        self.writer = Mock()
        self.writer.isOpened.return_value = True
        self.processor = Mock()
        self.processor.process_frame.side_effect = self._process_frame
        self.classifier = Mock()
        self.classifier.predict.return_value = {
            "class_id": 0, "label": "test scene", "confidence": 1.0,
        }
        patches = ExitStack()
        self.addCleanup(patches.close)
        self.probe = patches.enter_context(
            patch.object(video_runner, "gp_probe_video", return_value=self.info)
        )
        patches.enter_context(
            patch.object(video_runner, "gp_new_video_state", return_value={
                "partial_prediction": None,
            })
        )
        self.capture_factory = patches.enter_context(
            patch.object(video_runner.cv2, "VideoCapture", return_value=self.capture)
        )
        self.writer_factory = patches.enter_context(
            patch.object(video_runner.cv2, "VideoWriter", return_value=self.writer)
        )
        self.render = patches.enter_context(
            patch.object(
                video_runner,
                "gp_render_video_frame",
                side_effect=lambda prediction, visuals: cv2.cvtColor(
                    visuals["rgb"], cv2.COLOR_RGB2BGR
                ),
            )
        )
        patches.enter_context(redirect_stdout(StringIO()))

    def _process_frame(
        self, frame: np.ndarray, timestamp: float, frame_index: int, state: dict
    ) -> tuple[dict, dict]:
        prediction = gp_empty_view(frame_index, timestamp, frame.shape[:2])
        prediction["test_marker"] = frame_index
        state["partial_prediction"] = prediction
        return prediction, {"rgb": cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)}

    def _runner(self, **options: object) -> GPVideoRunner:
        return GPVideoRunner(
            frame_processor=self.processor,
            scene_classifier=self.classifier,
            options=replace(self.options, **options),
            settings_snapshot=self.snapshot,
            device="cpu",
            gpu_name=None,
        )

    def _read_outputs(self, runner: GPVideoRunner) -> tuple[dict, list, list]:
        run = runner.last_run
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

    def test_frame_limit_writes_consistent_records_and_manifest(self) -> None:
        runner = self._runner(max_frames=2)
        result = runner.run()
        self.assertIs(result, runner.last_run)
        manifest, predictions, metrics = self._read_outputs(runner)
        self.assertTrue(manifest["completed"])
        self.assertEqual(manifest["stop_reason"], "max_frames")
        self.assertEqual(manifest["frames_written"], 2)
        self.assertEqual([p["output_frame_index"] for p in predictions], [0, 1])
        self.assertEqual([p["frame_index"] for p in predictions], [0, 1])
        self.assertEqual([int(row["frame_index"]) for row in metrics], [0, 1])
        self.assertEqual(manifest["settings"]["GP_CUSTOM_VALUE"], 3)
        for excluded in (
            "GP_BODY_WORKER_SOURCE", "GP_FRAME_FIELDS", "GP_UNSUPPORTED", "unrelated",
        ):
            self.assertNotIn(excluded, manifest["settings"])
        self.assertEqual(self.writer.write.call_count, 2)
        self.capture.release.assert_called_once_with()
        self.writer.release.assert_called_once_with()

    def test_timing_and_stride_preserve_source_timestamps(self) -> None:
        runner = self._runner(start_seconds=0.1, end_seconds=0.5, frame_stride=2)
        runner.run()
        manifest, predictions, _ = self._read_outputs(runner)
        self.assertEqual(manifest["stop_reason"], "end_seconds")
        self.assertEqual(manifest["output_fps"], 5.0)
        self.assertEqual([p["frame_index"] for p in predictions], [1, 3])
        self.assertEqual([p["timestamp_s"] for p in predictions], [0.1, 0.3])

    def test_video_can_be_disabled_without_skipping_prediction_files(self) -> None:
        runner = self._runner(max_frames=2, save_video=False)
        runner.run()
        manifest, predictions, _ = self._read_outputs(runner)
        self.assertEqual(manifest["frames_written"], 0)
        self.assertTrue(all(p["output_frame_index"] is None for p in predictions))
        self.writer_factory.assert_not_called()
        self.capture.release.assert_called_once_with()

    def test_normal_eof_completes_the_run(self) -> None:
        runner = self._runner()
        runner.run()
        self.assertTrue(runner.last_run["manifest"]["completed"])
        self.assertEqual(runner.last_run["manifest"]["stop_reason"], "eof_or_decode_end")

    def test_early_decode_end_retains_available_outputs(self) -> None:
        self.info["frame_count_reported"] = 10
        runner = self._runner()
        runner.run()
        manifest, predictions, _ = self._read_outputs(runner)
        self.assertFalse(manifest["completed"])
        self.assertEqual(manifest["stop_reason"], "early_decode_end")
        self.assertEqual(len(predictions), 5)

    def test_no_selected_frames_still_produces_a_final_manifest(self) -> None:
        runner = self._runner(start_seconds=1.0)
        runner.run()
        manifest, predictions, _ = self._read_outputs(runner)
        self.assertFalse(manifest["completed"])
        self.assertEqual(manifest["stop_reason"], "no_frames_selected_or_decoded")
        self.assertEqual(predictions, [])
        self.writer_factory.assert_not_called()

    def test_capture_open_failure_retains_manifest_and_releases_capture(self) -> None:
        self.capture.isOpened.return_value = False
        runner = self._runner()
        with self.assertRaisesRegex(RuntimeError, "Input video could not be reopened"):
            runner.run()
        self.assertFalse(runner.last_run["manifest"]["completed"])
        self.assertEqual(runner.last_run["manifest"]["frames_attempted"], 0)
        self.assertTrue(runner.last_run["paths"]["manifest"].is_file())
        self.capture.release.assert_called_once_with()
        self.writer_factory.assert_not_called()

    def test_writer_open_failure_releases_both_resources(self) -> None:
        self.writer.isOpened.return_value = False
        runner = self._runner()
        with self.assertRaisesRegex(RuntimeError, "MP4 writer could not open"):
            runner.run()
        manifest, predictions, _ = self._read_outputs(runner)
        self.assertFalse(manifest["completed"])
        self.assertEqual(predictions, [])
        self.capture.release.assert_called_once_with()
        self.writer.release.assert_called_once_with()

    def test_changed_frame_dimensions_preserve_the_first_output_frame(self) -> None:
        self.render.side_effect = [self.frames[0], np.zeros((48, 66, 3), np.uint8)]
        runner = self._runner()
        with self.assertRaisesRegex(RuntimeError, "Video frame dimensions changed"):
            runner.run()
        manifest, predictions, _ = self._read_outputs(runner)
        self.assertEqual(manifest["frames_written"], 1)
        self.assertEqual(len(predictions), 1)
        self.capture.release.assert_called_once_with()
        self.writer.release.assert_called_once_with()

    def test_pipeline_failure_writes_partial_prediction_before_raising(self) -> None:
        def fail(frame, timestamp, frame_index, state):
            prediction, visuals = self._process_frame(frame, timestamp, frame_index, state)
            if frame_index == 1:
                prediction["detected_people_count"] = 7
                raise RuntimeError("test pipeline failure")
            return prediction, visuals

        self.processor.process_frame.side_effect = fail
        runner = self._runner()
        with self.assertRaisesRegex(RuntimeError, "test pipeline failure"):
            runner.run()
        manifest, predictions, _ = self._read_outputs(runner)
        self.assertFalse(manifest["completed"])
        self.assertEqual(manifest["stop_reason"], "model_or_pipeline_error")
        self.assertEqual(manifest["status_counts"]["error"], 1)
        self.assertEqual(predictions[-1]["detected_people_count"], 7)
        self.assertEqual(predictions[-1]["status"], "error")
        self.assertEqual(runner.last_run["last_prediction"], predictions[-1])
        self.capture.release.assert_called_once_with()
        self.writer.release.assert_called_once_with()

    def test_pipeline_error_can_continue_after_writing_an_empty_fallback(self) -> None:
        def fail(frame, timestamp, frame_index, state):
            if frame_index == 1:
                raise RuntimeError("test pipeline failure")
            return self._process_frame(frame, timestamp, frame_index, state)

        self.processor.process_frame.side_effect = fail
        runner = self._runner(stop_on_error=False)
        runner.run()
        manifest, predictions, _ = self._read_outputs(runner)
        self.assertTrue(manifest["completed"])
        self.assertEqual(len(predictions), 5)
        self.assertEqual(predictions[1]["status"], "error")
        self.assertEqual(predictions[1]["detected_people_count"], 0)
        self.assertEqual(manifest["status_counts"], {"ok": 4, "skipped": 0, "error": 1})

    def test_scene_failure_preserves_prior_outputs_and_surfaces(self) -> None:
        self.classifier.predict.side_effect = [
            self.classifier.predict.return_value, RuntimeError("test scene failure"),
        ]
        runner = self._runner()
        with self.assertRaisesRegex(RuntimeError, "test scene failure"):
            runner.run()
        manifest, predictions, _ = self._read_outputs(runner)
        self.assertEqual(len(predictions), 1)
        self.assertEqual(manifest["stop_reason"], "error: RuntimeError: test scene failure")
        self.capture.release.assert_called_once_with()
        self.writer.release.assert_called_once_with()

    def test_interruption_returns_partial_outputs_and_closes_resources(self) -> None:
        self.capture.read.side_effect = [
            (True, self.frames[0]), (True, self.frames[1]), KeyboardInterrupt(),
        ]
        runner = self._runner()
        self.assertIs(runner.run(), runner.last_run)
        manifest, predictions, _ = self._read_outputs(runner)
        self.assertFalse(manifest["completed"])
        self.assertEqual(manifest["stop_reason"], "interrupted")
        self.assertEqual(len(predictions), 2)
        self.capture.release.assert_called_once_with()
        self.writer.release.assert_called_once_with()

    def test_preflight_failure_has_no_output_or_capture_side_effects(self) -> None:
        runner = self._runner(max_frames=0)
        with self.assertRaisesRegex(ValueError, "GP_MAX_FRAMES must be a positive integer"):
            runner.run()
        self.assertIsNone(runner.last_run)
        self.assertFalse(self.options.output_root.exists())
        self.probe.assert_not_called()
        self.capture_factory.assert_not_called()

    def test_preflight_failure_keeps_the_previous_run_inspectable(self) -> None:
        runner = self._runner(max_frames=1)
        previous = runner.run()
        runner.options.max_frames = 0
        with self.assertRaises(ValueError):
            runner.run()
        self.assertIs(runner.last_run, previous)
        self.capture_factory.assert_called_once()

    def test_raw_numpy_bounds_are_validated_but_omitted_from_manifest(self) -> None:
        self.snapshot["GP_TOPDOWN_X_LIMITS"] = np.array([-10.0, 10.0])
        runner = self._runner(max_frames=1)
        runner.run()
        self.assertNotIn("GP_TOPDOWN_X_LIMITS", runner.last_run["manifest"]["settings"])

    def test_validation_rejects_invalid_runtime_options_and_static_settings(self) -> None:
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
            ("GP_OUTPUT_MAX_WIDTH", 319),
        ):
            snapshot = dict(self.snapshot)
            snapshot[name] = value
            with self.subTest(setting=name), self.assertRaises(ValueError):
                gp_validate_video_settings(self.options, snapshot)


if __name__ == "__main__":
    unittest.main()
