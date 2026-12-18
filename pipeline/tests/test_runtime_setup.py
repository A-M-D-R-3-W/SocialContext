"""Check command parsing, device selection, and pipeline setup."""

import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

PIPELINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_DIR))

import main as entry
from social_context import settings
from social_context.runtime import runtime_setup

DeviceInfo = entry.DeviceInfo
select_device = entry.select_device


class StubDevice:
    def __init__(self, name: str) -> None:
        parts = name.split(":")
        self.type = parts[0]
        self.index = int(parts[1]) if len(parts) == 2 else None

    def __str__(self) -> str:
        return self.type if self.index is None else f"{self.type}:{self.index}"


def fake_torch(available: bool, *, hip: str | None = None, cuda: str | None = None):
    return SimpleNamespace(
        device=Mock(side_effect=StubDevice),
        version=SimpleNamespace(hip=hip, cuda=cuda),
        cuda=SimpleNamespace(
            is_available=Mock(return_value=available),
            set_device=Mock(),
            get_device_name=Mock(return_value="Fixture GPU"),
        ),
    )


class RuntimeSetupTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory(prefix="runtime_setup_test_")
        self.root = Path(temporary.name).resolve()
        self.addCleanup(temporary.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        self.patches = ExitStack()
        self.addCleanup(self.patches.close)
        self.patches.enter_context(patch.dict(os.environ, dict(os.environ), clear=True))
        self.workdir = self.root / "pipeline"
        self.workdir.mkdir()
        self.default_video = self.workdir / "video_input/input.mp4"
        self.default_video.parent.mkdir()
        self.default_video.write_bytes(b"fixture")

    def test_default_arguments(self) -> None:
        command, options = entry._parse_options(["--video", str(self.default_video)])
        self.assertEqual(command, "social-context")
        self.assertEqual(options.video_path, self.default_video)
        self.assertEqual(options.output_root, entry.DEFAULT_OUTPUT)
        self.assertEqual(options.device, "auto")
        self.assertIsNone(options.max_frames)

    def test_relative_paths_resolve_before_runtime_changes_cwd(self) -> None:
        caller = self.root / "caller"
        caller.mkdir()
        (caller / "input.mp4").write_bytes(b"fixture")
        os.chdir(caller)
        command, options = entry._parse_options(
            ["--video", "input.mp4", "--output", "results", "--max-frames", "2"]
        )
        runtime_setup.gp_configure_runtime(self.workdir)
        self.assertEqual(command, "social-context")
        self.assertEqual(options.video_path, caller / "input.mp4")
        self.assertEqual(options.output_root, caller / "results")
        self.assertEqual(options.max_frames, 2)
        self.assertEqual(Path.cwd(), self.workdir)

    def test_global_device_and_explicit_command(self) -> None:
        command, options = entry._parse_options([
            "--device", "cuda:0", "social-context", "--video", str(self.default_video),
        ])
        self.assertEqual(command, "social-context")
        self.assertEqual(options.device, "cuda:0")

    def test_invalid_arguments_keep_argparse_errors(self) -> None:
        cases = [
            (["--max-frames", "0"], "--max-frames must be a positive integer"),
            (["--max-frames", "-1"], "--max-frames must be a positive integer"),
            (["--video", str(self.root / "missing.mp4")], "Video not found:"),
            (["--unknown"], "unrecognized arguments:"),
        ]
        for argv, message in cases:
            with self.subTest(argv=argv), redirect_stderr(StringIO()) as errors:
                with self.assertRaises(SystemExit) as error:
                    entry._parse_options(argv)
                self.assertEqual(error.exception.code, 2)
                self.assertIn(message, errors.getvalue())

    def test_help_does_not_require_torch_or_video(self) -> None:
        with patch.dict(sys.modules, {"torch": None}), redirect_stdout(StringIO()):
            with self.assertRaises(SystemExit) as error:
                entry._parse_options(["--help"])
        self.assertEqual(error.exception.code, 0)

    def test_runtime_sets_cache_defaults_without_creating_directories(self) -> None:
        for name in ("HF_HOME", "YOLO_CONFIG_DIR", "MPLCONFIGDIR"):
            os.environ.pop(name, None)
        cache = runtime_setup.gp_configure_runtime(self.workdir)
        self.assertEqual(cache, self.workdir / ".cache")
        self.assertEqual(os.environ["HF_HOME"], str(cache / "huggingface"))
        self.assertFalse(cache.exists())

    def test_auto_selects_cpu_when_accelerator_unavailable(self) -> None:
        torch = fake_torch(False)
        with patch.dict(sys.modules, {"torch": torch}):
            info = select_device("auto")
        self.assertEqual(str(info.device), "cpu")
        self.assertEqual(info.backend, "cpu")

    def test_auto_selects_nvidia_cuda(self) -> None:
        torch = fake_torch(True, cuda="12.4")
        with patch.dict(sys.modules, {"torch": torch}):
            info = select_device("auto")
        self.assertEqual(str(info.device), "cuda:0")
        self.assertEqual(info.backend, "nvidia")
        torch.cuda.set_device.assert_called_once_with(info.device)

    def test_auto_selects_rocm_radeon(self) -> None:
        torch = fake_torch(True, hip="6.2")
        with patch.dict(sys.modules, {"torch": torch}):
            info = select_device("auto")
        self.assertEqual(info.backend, "radeon")
        self.assertEqual(str(info.device), "cuda:0")

    def test_auto_falls_back_for_unknown_accelerator(self) -> None:
        torch = fake_torch(True)
        with patch.dict(sys.modules, {"torch": torch}):
            info = select_device("auto")
        self.assertEqual(info.backend, "cpu")
        torch.cuda.set_device.assert_not_called()

    def test_explicit_cuda_requires_available_known_accelerator(self) -> None:
        unavailable = fake_torch(False)
        with patch.dict(sys.modules, {"torch": unavailable}):
            with self.assertRaisesRegex(RuntimeError, "unavailable"):
                select_device("cuda")
        unknown = fake_torch(True)
        with patch.dict(sys.modules, {"torch": unknown}):
            with self.assertRaisesRegex(RuntimeError, "not identified"):
                select_device("cuda:0")

    def test_help_runs_without_deleted_package_entry_point(self) -> None:
        result = subprocess.run(
            [sys.executable, "-B", "main.py", "--help"],
            cwd=PIPELINE_DIR,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--device", result.stdout)
        self.assertIn("social-context", result.stdout)


class MainDispatchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.options = entry.GPCommandLineOptions(
            Path("input.mp4"), Path("outputs"), "cpu", 7,
        )
        self.device_info = DeviceInfo(StubDevice("cpu"), "cpu", None)

    def test_main_selects_device_and_runs_default_command(self) -> None:
        with (
            patch.object(entry, "_parse_options", return_value=("social-context", self.options)),
            patch.object(entry, "select_device", return_value=self.device_info) as select,
            patch.object(entry, "_run_social_context", return_value=0) as run,
        ):
            self.assertEqual(entry.main([]), 0)
        select.assert_called_once_with("cpu")
        run.assert_called_once_with(self.options, self.device_info)

    def test_main_converts_runtime_errors_to_failure_status(self) -> None:
        with (
            patch.object(entry, "_parse_options", return_value=("social-context", self.options)),
            patch.object(entry, "select_device", side_effect=RuntimeError("GPU failure")),
            redirect_stderr(StringIO()) as errors,
        ):
            self.assertEqual(entry.main([]), 1)
        self.assertIn("GPU failure", errors.getvalue())


class SceneDisplayTests(unittest.TestCase):
    def test_raw_json_prediction_is_separate_from_smoothed_display(self) -> None:
        state = entry._SceneDisplayState(3)
        state.update({"class_id": 0, "label": "classroom", "confidence": 0.90})
        state.update({"class_id": 1, "label": "hallway", "confidence": 0.80})
        state.update({"class_id": 0, "label": "classroom", "confidence": 0.70})

        self.assertEqual(state.display_label, "classroom")
        self.assertEqual(state.display_confidence, 0.70)
        self.assertEqual(
            state.raw_scene_for_json(),
            {"class_id": 0, "label": "classroom", "confidence": 0.70},
        )

    def test_scene_display_starts_without_an_overlay_value(self) -> None:
        state = entry._SceneDisplayState(3)
        self.assertIsNone(state.display_label)
        self.assertIsNone(state.display_confidence)
        self.assertIsNone(state.raw_scene_for_json())


class ActivityIntegrationTests(unittest.TestCase):
    def test_classifies_observed_groups_and_skips_held_or_failed_groups(self) -> None:
        class FakeActivityModel:
            def __init__(self) -> None:
                self.calls = []

            def predict(self, crop):
                self.calls.append(crop.size)
                if len(self.calls) == 2:
                    raise RuntimeError("fixture activity failure")
                return {
                    "scores": {"conversation": 0.82, "standing": 0.61},
                    "predicted_labels": ["conversation", "standing"],
                    "top_label": "conversation",
                    "top_confidence": 0.82,
                }

        prediction = {
            "groups": [
                {"status": "observed", "box_xyxy": np.array([2, 3, 8, 9])},
                {"status": "observed", "box_xyxy": np.array([10, 10, 16, 16])},
                {"status": "held", "box_xyxy": np.array([18, 18, 24, 24])},
            ]
        }
        model = FakeActivityModel()
        entry._classify_observed_groups(
            np.zeros((32, 32, 3), dtype=np.uint8),
            prediction,
            model,
        )

        self.assertEqual(model.calls, [(6, 6), (6, 6)])
        self.assertIn("activity", prediction["groups"][0])
        self.assertNotIn("activity", prediction["groups"][1])
        self.assertNotIn("activity", prediction["groups"][2])


class SessionBuildTests(unittest.TestCase):
    def setUp(self) -> None:
        import importlib

        self.pipeline = importlib.import_module("social_context.run_social_context")
        self.patches = ExitStack()
        self.addCleanup(self.patches.close)
        self.patches.enter_context(redirect_stdout(StringIO()))
        self.workdir = PIPELINE_DIR
        self.options = entry.GPCommandLineOptions(
            self.workdir / "input.mp4", self.workdir / "outputs", "cpu", 7,
        )
        self.device_info = DeviceInfo(StubDevice("cpu"), "cpu", None)
        self.worker = Mock()
        self.ground = Mock()
        self.depth = Mock()
        self.person = Mock()
        self.frame_processor = Mock()
        self.patches.enter_context(
            patch.object(self.pipeline, "gp_configure_runtime", return_value=self.workdir / ".cache")
        )
        self.prepare_source = Mock()
        self.setup_worker = Mock(return_value=self.worker)
        self.make_frame_processor = Mock(return_value=self.frame_processor)
        fake_state = {"tracker": Mock(), "group_memory": Mock(), "stabilizer": Mock(), "partial_prediction": None}
        modules = {
            "social_context.inference.ground_segmentation": SimpleNamespace(
                GPGroundSegmenter=Mock(return_value=self.ground),
            ),
            "social_context.inference.depth_estimation": SimpleNamespace(
                GPDepthEstimator=Mock(return_value=self.depth),
            ),
            "social_context.inference.person_detection": SimpleNamespace(
                GPPersonDetector=Mock(return_value=self.person),
            ),
            "social_context.inference.body_orientation_worker": SimpleNamespace(
                gp_setup_body_orientation=self.setup_worker,
            ),
            "social_context.runtime.model_sources": SimpleNamespace(
                gp_prepare_da3_source=self.prepare_source,
            ),
            "social_context.runtime.frame_processing": SimpleNamespace(
                GPFrameProcessor=self.make_frame_processor,
                gp_new_video_state=Mock(return_value=fake_state),
            ),
        }
        self.patches.enter_context(patch.dict(sys.modules, modules))

    def test_builds_session_without_scene_classifier_or_video_runner(self) -> None:
        session = self.pipeline.build_social_context_session(
            self.options,
            self.device_info,
            {"path": "input.mp4", "fps": 10.0},
        )
        self.prepare_source.assert_called_once_with(self.workdir / ".cache")
        self.make_frame_processor.assert_called_once_with(
            ground_segmenter=self.ground,
            depth_estimator=self.depth,
            person_detector=self.person,
            body_worker=self.worker,
        )
        self.assertEqual(session.settings_snapshot["GP_MAX_FRAMES"], 7)
        session.close()
        self.worker.close.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
