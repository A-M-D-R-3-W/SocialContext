"""Check startup behavior without loading model weights or querying a GPU."""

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

PIPELINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_DIR))

from social_context.runtime import runtime_setup
from social_context import settings
from social_context import cli as entry
from social_context.runtime.runtime_setup import GPCommandLineOptions
from social_context.runtime.video_runner import GPVideoRunOptions


class StubDevice:
    def __init__(self, name: str) -> None:
        parts = name.split(":")
        self.type = parts[0]
        self.index = int(parts[1]) if len(parts) == 2 else None

    def __str__(self) -> str:
        if self.index is None:
            return self.type
        return f"{self.type}:{self.index}"


def fake_torch(available: bool, hip: str | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        device=Mock(side_effect=StubDevice),
        version=SimpleNamespace(hip=hip),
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
        self.assertEqual(self.root.parent, Path(tempfile.gettempdir()).resolve())
        self.assertTrue(self.root.name.startswith("runtime_setup_test_"))
        self.addCleanup(temporary.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        self.patches = ExitStack()
        self.addCleanup(self.patches.close)
        self.patches.enter_context(patch.dict(os.environ, dict(os.environ), clear=True))
        self.workdir = self.root / "pipeline"
        self.workdir.mkdir()
        self.default_video = (
            self.workdir / "video_input/Berkeley Campus Tour - 4m38s-4m50s.mp4"
        )
        self.default_video.parent.mkdir()
        self.default_video.write_bytes(b"fixture")

    def test_default_arguments_match_existing_paths_and_flags(self) -> None:
        options = runtime_setup.gp_parse_runtime_options(self.workdir, [])
        self.assertEqual(options.video_path, self.default_video)
        self.assertEqual(options.output_root, self.workdir / "video_outputs")
        self.assertEqual(options.device, "auto")
        self.assertIsNone(options.max_frames)

    def test_relative_paths_resolve_before_the_working_directory_changes(self) -> None:
        caller = self.root / "caller"
        caller.mkdir()
        (caller / "input.mp4").write_bytes(b"fixture")
        os.chdir(caller)
        options = runtime_setup.gp_parse_runtime_options(
            self.workdir,
            ["--video", "input.mp4", "--output", "results", "--max-frames", "2"],
        )
        runtime_setup.gp_configure_runtime(self.workdir)
        self.assertEqual(options.video_path, caller / "input.mp4")
        self.assertEqual(options.output_root, caller / "results")
        self.assertEqual(options.max_frames, 2)
        self.assertEqual(Path.cwd(), self.workdir)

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
                    runtime_setup.gp_parse_runtime_options(self.workdir, argv)
                self.assertEqual(error.exception.code, 2)
                self.assertIn(message, errors.getvalue())

    def test_help_does_not_require_a_video_or_import_torch(self) -> None:
        with patch.dict(sys.modules, {"torch": None}), redirect_stdout(StringIO()):
            with self.assertRaises(SystemExit) as error:
                runtime_setup.gp_parse_runtime_options(self.root / "missing", ["--help"])
        self.assertEqual(error.exception.code, 0)

    def test_runtime_sets_cache_defaults_without_creating_directories(self) -> None:
        for name in ("HF_HOME", "YOLO_CONFIG_DIR", "MPLCONFIGDIR"):
            os.environ.pop(name, None)
        cache = runtime_setup.gp_configure_runtime(self.workdir)
        self.assertEqual(cache, self.workdir / ".cache")
        self.assertEqual(os.environ["HF_HOME"], str(cache / "huggingface"))
        self.assertEqual(os.environ["YOLO_CONFIG_DIR"], str(cache / "ultralytics"))
        self.assertEqual(os.environ["MPLCONFIGDIR"], str(cache / "matplotlib"))
        self.assertFalse(cache.exists())

    def test_runtime_preserves_existing_environment_overrides(self) -> None:
        names = ("HF_HOME", "YOLO_CONFIG_DIR", "MPLCONFIGDIR")
        for name in names:
            os.environ[name] = "custom cache"
        runtime_setup.gp_configure_runtime(self.workdir)
        self.assertTrue(all(os.environ[name] == "custom cache" for name in names))

    def test_auto_selects_cpu_when_cuda_is_unavailable(self) -> None:
        torch = fake_torch(available=False)
        with patch.dict(sys.modules, {"torch": torch}):
            device, gpu_name = runtime_setup.gp_select_device("auto")
        self.assertEqual(str(device), "cpu")
        self.assertIsNone(gpu_name)
        torch.cuda.set_device.assert_not_called()

    def test_auto_and_explicit_cuda_select_the_expected_device(self) -> None:
        for requested, expected in (("auto", "cuda:0"), ("cuda", "cuda:0"), ("cuda:2", "cuda:2")):
            with self.subTest(device=requested):
                torch = fake_torch(available=True)
                with patch.dict(sys.modules, {"torch": torch}):
                    device, gpu_name = runtime_setup.gp_select_device(requested)
                self.assertEqual(str(device), expected)
                self.assertEqual(gpu_name, "Fixture GPU")
                torch.cuda.set_device.assert_called_once_with(device)
                torch.cuda.get_device_name.assert_called_once_with(device)

    def test_cpu_is_normalized_without_querying_cuda(self) -> None:
        torch = fake_torch(available=True)
        with patch.dict(sys.modules, {"torch": torch}):
            device, gpu_name = runtime_setup.gp_select_device("cpu:3")
        self.assertEqual(str(device), "cpu")
        self.assertIsNone(gpu_name)
        torch.cuda.is_available.assert_not_called()

    def test_unsupported_devices_keep_existing_errors(self) -> None:
        cases = [
            ("cuda:0", fake_torch(False), RuntimeError, "CUDA is unavailable"),
            ("cuda:0", fake_torch(True, "fixture hip"), ValueError, "AMD GPU support"),
            ("mps", fake_torch(True), ValueError, "Supported devices are"),
        ]
        for requested, torch, error_type, message in cases:
            with self.subTest(device=requested), patch.dict(sys.modules, {"torch": torch}):
                with self.assertRaisesRegex(error_type, message):
                    runtime_setup.gp_select_device(requested)

    def test_entry_import_and_help_work_without_site_packages(self) -> None:
        code = (
            "import os, sys; "
            f"sys.path.insert(0, {str(PIPELINE_DIR)!r}); "
            "cwd = os.getcwd(); environment = dict(os.environ); "
            "sys.argv = ['import-check', '--unknown']; "
            "import yolo26_socialcontextpipeline_simplified as entry; "
            "from social_context.cli import main; "
            "assert entry.main is main; "
            "assert callable(entry.main); "
            "assert os.getcwd() == cwd and dict(os.environ) == environment; "
            "assert not any(name in sys.modules for name in "
            "('torch', 'numpy', 'cv2', 'ultralytics', 'matplotlib', 'social_context.inference.depth_estimation'))"
        )
        imported = subprocess.run(
            [sys.executable, "-B", "-S", "-c", code], capture_output=True, text=True,
        )
        self.assertEqual(imported.returncode, 0, imported.stderr)
        self.assertEqual(imported.stdout, "")
        commands = [
            [str(PIPELINE_DIR / "yolo26_socialcontextpipeline_simplified.py")],
            ["-m", "social_context"],
        ]
        for command in commands:
            with self.subTest(command=command):
                help_result = subprocess.run(
                    [sys.executable, "-B", "-S", *command, "--help"],
                    cwd=PIPELINE_DIR,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(help_result.returncode, 0, help_result.stderr)
                self.assertIn("--max-frames", help_result.stdout)


class EntryPointTests(unittest.TestCase):
    def setUp(self) -> None:
        self.patches = ExitStack()
        self.addCleanup(self.patches.close)
        self.patches.enter_context(redirect_stdout(StringIO()))
        self.workdir = PIPELINE_DIR
        self.options = GPCommandLineOptions(
            self.workdir / "input.mp4", self.workdir / "outputs", "cpu", 7,
        )
        self.run_result = {"manifest": {"completed": True}}
        self.worker = Mock()
        self.runner = Mock()
        self.runner.run.return_value = self.run_result
        self.ground = Mock()
        self.depth = Mock()
        self.person = Mock()
        self.scene = SimpleNamespace(classes=["first", "second"])
        self.frame_processor = Mock()
        self.parse = self.patches.enter_context(
            patch.object(entry, "gp_parse_runtime_options", return_value=self.options)
        )
        self.configure = self.patches.enter_context(
            patch.object(entry, "gp_configure_runtime", return_value=self.workdir / ".cache")
        )
        self.patches.enter_context(
            patch.object(entry, "gp_select_device", return_value=(StubDevice("cpu"), None))
        )
        self.prepare_source = Mock()
        self.setup_worker = Mock(return_value=self.worker)
        self.make_frame_processor = Mock(return_value=self.frame_processor)
        self.make_runner = Mock(return_value=self.runner)
        self.report = Mock()
        self.prepare_video = Mock()
        modules = {
            "inference.ground_segmentation": SimpleNamespace(GPGroundSegmenter=Mock(return_value=self.ground)),
            "inference.depth_estimation": SimpleNamespace(GPDepthEstimator=Mock(return_value=self.depth)),
            "inference.person_detection": SimpleNamespace(GPPersonDetector=Mock(return_value=self.person)),
            "inference.scene_classifier": SimpleNamespace(GPSceneClassifier=Mock(return_value=self.scene)),
            "inference.body_orientation_worker": SimpleNamespace(gp_setup_body_orientation=self.setup_worker),
            "runtime.model_sources": SimpleNamespace(gp_prepare_da3_source=self.prepare_source),
            "runtime.frame_processing": SimpleNamespace(GPFrameProcessor=self.make_frame_processor),
            "runtime.video_runner": SimpleNamespace(
                GPVideoRunOptions=GPVideoRunOptions, GPVideoRunner=self.make_runner,
            ),
            "runtime.video_io": SimpleNamespace(gp_probe_video=Mock(return_value={"path": "input.mp4"})),
            "outputs.run_results": SimpleNamespace(
                gp_report_video_run=self.report, gp_prepare_browser_video=self.prepare_video,
            ),
        }
        modules = {f"social_context.{name}": module for name, module in modules.items()}
        self.patches.enter_context(patch.dict(sys.modules, modules))

    def test_main_passes_explicit_dependencies_and_runtime_settings(self) -> None:
        self.assertIs(entry.main(["--max-frames", "7"]), self.run_result)
        self.parse.assert_called_once_with(self.workdir, ["--max-frames", "7"])
        self.configure.assert_called_once_with(self.workdir)
        self.prepare_source.assert_called_once_with(self.workdir / ".cache")
        self.make_frame_processor.assert_called_once_with(
            ground_segmenter=self.ground,
            depth_estimator=self.depth,
            person_detector=self.person,
            body_worker=self.worker,
        )
        arguments = self.make_runner.call_args.kwargs
        self.assertIs(arguments["frame_processor"], self.frame_processor)
        self.assertIs(arguments["scene_classifier"], self.scene)
        self.assertEqual(arguments["options"].max_frames, 7)
        snapshot = arguments["settings_snapshot"]
        self.assertEqual(snapshot["GP_VIDEO_PATH"], self.options.video_path)
        self.assertEqual(snapshot["GP_OUTPUT_ROOT"], self.options.output_root)
        self.assertEqual(snapshot["GP_DEVICE"], "cpu")
        self.assertFalse(snapshot["GP_BODY_HALF"])
        self.assertEqual(snapshot["GP_SCENE_CLASSES"], self.scene.classes)
        self.assertNotIn("GP_PREPARE_BROWSER_VIDEO", snapshot)
        self.assertNotIn("GP_SHOW_LAST_FRAME", snapshot)
        self.worker.close.assert_called_once_with()
        self.report.assert_called_once_with(self.run_result)
        self.prepare_video.assert_called_once_with(
            self.run_result, prepare_browser_video=settings.GP_PREPARE_BROWSER_VIDEO,
        )

    def test_source_preparation_precedes_the_depth_import(self) -> None:
        import builtins

        real_import = builtins.__import__

        def check_order(name, *args, **kwargs):
            if name == "inference.depth_estimation":
                self.assertTrue(self.prepare_source.called)
            return real_import(name, *args, **kwargs)

        with patch.object(builtins, "__import__", side_effect=check_order):
            entry.main([])

    def test_worker_closes_on_run_failure_and_reports_are_skipped(self) -> None:
        self.runner.run.side_effect = RuntimeError("fixture run failure")
        with self.assertRaisesRegex(RuntimeError, "fixture run failure"):
            entry.main([])
        self.worker.close.assert_called_once_with()
        self.report.assert_not_called()
        self.prepare_video.assert_not_called()

    def test_worker_closes_if_frame_processor_initialization_fails(self) -> None:
        self.make_frame_processor.side_effect = RuntimeError("fixture setup failure")
        with self.assertRaisesRegex(RuntimeError, "fixture setup failure"):
            entry.main([])
        self.worker.close.assert_called_once_with()
        self.runner.run.assert_not_called()

    def test_disabled_worker_stays_optional(self) -> None:
        self.setup_worker.return_value = None
        with patch.object(settings, "GP_BODY_ENABLED", False):
            self.assertIs(entry.main([]), self.run_result)
        self.assertIsNone(self.make_frame_processor.call_args.kwargs["body_worker"])
        self.assertFalse(self.make_runner.call_args.kwargs["settings_snapshot"]["GP_BODY_ENABLED"])
        self.worker.close.assert_not_called()

    def test_worker_is_already_closed_when_reporting_fails(self) -> None:
        self.report.side_effect = RuntimeError("fixture report failure")
        with self.assertRaisesRegex(RuntimeError, "fixture report failure"):
            entry.main([])
        self.worker.close.assert_called_once_with()
        self.prepare_video.assert_not_called()


if __name__ == "__main__":
    unittest.main()
