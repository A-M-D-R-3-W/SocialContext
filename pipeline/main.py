"""Application entry point for the social-context project."""

from __future__ import annotations

import argparse
import math
import sys
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:
    import torch


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_VIDEO = PROJECT_ROOT / "video_input/Berkeley Campus Tour - 4m38s-4m50s.mp4"
DEFAULT_OUTPUT = PROJECT_ROOT / "video_outputs"

# Scene inference is intentionally less frequent than social-context inference.
SCENE_SAMPLE_EVERY_N_FRAMES = 15
SCENE_SMOOTHING_WINDOW = 3

# The final frame contains the camera view and, when enabled, the top-down panel.
# None preserves the rendered dimensions; set an integer to cap the final width.
FINAL_OUTPUT_MAX_WIDTH: int | None = None
SUPPORTED_DEVICES = ("auto", "cpu", "cuda", "cuda:0")


# Store the selected PyTorch device and the backend providing it.
@dataclass(frozen=True)
class DeviceInfo:
    """The selected PyTorch device and the backend used to provide it."""

    device: "torch.device"
    backend: str
    gpu_name: str | None


# Store the command-line values shared by the application's commands.
@dataclass(frozen=True)
class GPCommandLineOptions:
    """Options shared by the social-context command and future commands."""

    video_path: Path
    output_root: Path
    device: str
    max_frames: int | None


# Identify whether the installed accelerator is NVIDIA CUDA or AMD ROCm.
def _backend_name(torch_module) -> str | None:
    """Identify the supported accelerator behind PyTorch's ``torch.cuda`` API."""
    if getattr(torch_module.version, "hip", None) is not None:
        return "radeon"
    if getattr(torch_module.version, "cuda", None) is not None:
        return "nvidia"
    return None


# Build CPU device information when acceleration is unavailable or not requested.
def _cpu_info(torch_module) -> DeviceInfo:
    return DeviceInfo(torch_module.device("cpu"), "cpu", None)


# Select the requested CPU, NVIDIA CUDA, or AMD ROCm execution device.
def select_device(requested_device: str) -> DeviceInfo:
    """Select a requested device, falling back to CPU only for ``auto``.

    ROCm exposes AMD GPUs through PyTorch's ``torch.cuda`` device namespace.
    Therefore both NVIDIA CUDA and AMD ROCm use ``cuda``/``cuda:0`` as the
    PyTorch device string; the backend label distinguishes them.
    """
    import torch

    if requested_device not in SUPPORTED_DEVICES:
        supported = ", ".join(SUPPORTED_DEVICES)
        raise ValueError(f"Unsupported device {requested_device!r}. Use one of: {supported}.")

    if requested_device == "cpu":
        return _cpu_info(torch)

    if requested_device == "auto":
        if not torch.cuda.is_available():
            return _cpu_info(torch)

        backend = _backend_name(torch)
        if backend is None:
            # Automatic selection must remain usable on an unrecognized setup.
            return _cpu_info(torch)
        requested_device = "cuda:0"
    else:
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"Requested device {requested_device} is unavailable. "
                "Check the GPU driver and PyTorch installation."
            )
        backend = _backend_name(torch)
        if backend is None:
            raise RuntimeError(
                "The requested CUDA device is available, but the PyTorch "
                "installation is not identified as CUDA or ROCm."
            )

    device = torch.device("cuda:0" if requested_device == "cuda" else requested_device)
    if device.type != "cuda":
        raise ValueError("Supported devices are auto, cpu, cuda, and cuda:0.")

    torch.cuda.set_device(device)
    return DeviceInfo(
        device=device,
        backend=backend,
        gpu_name=torch.cuda.get_device_name(device),
    )


# Track raw scene predictions separately from the smoothed video overlay.
class _SceneDisplayState:
    """Keep raw JSON predictions separate from the smoothed display label."""

    # Initialize the scene-label history and current display state.
    def __init__(self, smoothing_window: int) -> None:
        if isinstance(smoothing_window, bool) or smoothing_window < 1:
            raise ValueError("SCENE_SMOOTHING_WINDOW must be a positive integer.")
        self.recent_labels: deque[str] = deque(maxlen=smoothing_window)
        self.last_raw_scene: dict[str, Any] | None = None
        self.display_label: str | None = None
        self.display_confidence: float | None = None

    # Add a raw prediction and update the visible smoothed label.
    def update(self, raw_scene: dict[str, Any]) -> None:
        """Store a raw prediction and update only the visible smoothed state."""
        self.last_raw_scene = dict(raw_scene)
        self.recent_labels.append(str(raw_scene["label"]))
        self.display_label = Counter(self.recent_labels).most_common(1)[0][0]
        self.display_confidence = float(raw_scene["confidence"])

    # Return the latest raw scene result for JSON output.
    def raw_scene_for_json(self) -> dict[str, Any] | None:
        """Return the latest raw prediction, or ``None`` before first success."""
        return None if self.last_raw_scene is None else dict(self.last_raw_scene)


# Resize a decoded frame before both inference pipelines consume it.
def _resize_for_processing(frame, max_side: int):
    """Resize a decoded frame once before both model pipelines consume it."""
    import cv2

    height, width = frame.shape[:2]
    factor = min(1.0, max_side / max(height, width))
    size = (
        max(2, int(round(width * factor)) // 2 * 2),
        max(2, int(round(height * factor)) // 2 * 2),
    )
    if size == (width, height):
        return frame.copy()
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


# Resize the final combined frame after all overlays are rendered.
def _resize_final_output(frame, max_width: int | None = FINAL_OUTPUT_MAX_WIDTH):
    """Apply the only final-output resize after all overlays are rendered."""
    import cv2

    if max_width is None or frame.shape[1] <= max_width:
        return frame
    if isinstance(max_width, bool) or max_width < 2:
        raise ValueError("FINAL_OUTPUT_MAX_WIDTH must be None or at least 2.")
    scale = max_width / frame.shape[1]
    size = (
        max(2, int(max_width) // 2 * 2),
        max(2, int(round(frame.shape[0] * scale)) // 2 * 2),
    )
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


# Draw the smoothed scene label and confidence on the final frame.
def _draw_scene_overlay(frame, scene_state: _SceneDisplayState) -> None:
    """Draw the smoothed scene result in the lower-left camera area."""
    import cv2

    if scene_state.display_label is None or scene_state.display_confidence is None:
        return

    text = (
        f"Scene: {scene_state.display_label} "
        f"({scene_state.display_confidence:.1%})"
    )
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.60
    thickness = 2
    (text_width, text_height), baseline = cv2.getTextSize(
        text, font, scale, thickness
    )
    x = 8
    baseline_y = frame.shape[0] - 12
    top = max(0, baseline_y - text_height - baseline - 8)
    right = min(frame.shape[1] - 1, x + text_width + 14)
    bottom = min(frame.shape[0] - 1, baseline_y + 5)
    cv2.rectangle(frame, (0, top), (right, bottom), (20, 20, 20), -1)
    cv2.putText(
        frame,
        text,
        (x + 6, baseline_y),
        font,
        scale,
        (0, 255, 0),
        thickness,
        cv2.LINE_AA,
    )


# Convert one observed group's exact BGR box into the RGB image activity expects.
def _group_activity_crop(frame, group):
    """Return an exact observed-group crop as a PIL image, or ``None``."""
    import cv2
    import numpy as np
    from PIL import Image

    if group.get("status") != "observed":
        return None
    box = group.get("box_xyxy")
    if box is None:
        return None
    coordinates = np.asarray(box, dtype=float)
    if coordinates.shape != (4,) or not np.isfinite(coordinates).all():
        return None

    x1, y1, x2, y2 = np.rint(coordinates).astype(int)
    height, width = frame.shape[:2]
    x1, x2 = max(0, min(width, x1)), max(0, min(width, x2))
    y1, y2 = max(0, min(height, y1)), max(0, min(height, y2))
    if x2 <= x1 or y2 <= y1:
        return None

    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    return Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))


# Run activity inference for each observed group and omit failed results.
def _classify_observed_groups(frame, prediction, activity_model) -> None:
    """Attach successful activity results to the current prediction's groups."""
    for group in prediction.get("groups", []):
        crop = _group_activity_crop(frame, group)
        if crop is None:
            continue
        try:
            result = activity_model.predict(crop)
        except Exception:
            # Activity failures are isolated to this group and frame by design.
            continue
        group["activity"] = result


# Wrap activity label strings so all predicted labels fit on the video frame.
def _wrap_activity_labels(labels, font, scale, thickness, max_width):
    """Wrap complete activity-label fragments without splitting a label."""
    import cv2

    lines = []
    current = ""
    for label in labels:
        candidate = label if not current else f"{current}, {label}"
        text_width = cv2.getTextSize(candidate, font, scale, thickness)[0][0]
        if current and text_width > max_width:
            lines.append(current)
            current = label
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


# Draw all successful predicted activity labels beside their observed group.
def _draw_activity_overlay(frame, prediction) -> None:
    """Draw per-label activity percentages without drawing empty predictions."""
    import cv2
    import numpy as np

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.42
    thickness = 1
    image_width = int(prediction.get("image_size_wh", [frame.shape[1], 0])[0])
    image_width = max(1, min(frame.shape[1], image_width))

    for group in prediction.get("groups", []):
        activity = group.get("activity")
        if not isinstance(activity, dict):
            continue
        labels = activity.get("predicted_labels", [])
        scores = activity.get("scores", {})
        if not labels or not isinstance(scores, dict):
            continue

        box = group.get("box_xyxy")
        if box is None:
            continue
        coordinates = np.asarray(box, dtype=float)
        if coordinates.shape != (4,) or not np.isfinite(coordinates).all():
            continue
        x1, y1, x2, y2 = np.rint(coordinates).astype(int)
        x1 = max(0, min(image_width - 1, x1))
        y1 = max(0, min(frame.shape[0] - 1, y1))
        x2 = max(x1 + 1, min(image_width, x2))
        y2 = max(y1 + 1, min(frame.shape[0], y2))

        fragments = []
        for label in labels:
            score = scores.get(label)
            if score is None:
                fragments.append(str(label))
            else:
                fragments.append(f"{label} ({float(score):.1%})")
        lines = _wrap_activity_labels(
            fragments,
            font,
            scale,
            thickness,
            max(120, image_width - x1 - 8),
        )
        if not lines:
            continue

        sizes = [cv2.getTextSize(line, font, scale, thickness) for line in lines]
        line_height = max(height + baseline for (width, height), baseline in sizes) + 4
        start_y = y2 + line_height
        if start_y + (len(lines) - 1) * line_height > frame.shape[0] - 4:
            start_y = max(
                line_height,
                y1 - 6 - (len(lines) - 1) * line_height,
            )
        top = max(0, start_y - sizes[0][0][1] - sizes[0][1] - 4)
        bottom = min(
            frame.shape[0] - 1,
            start_y + (len(lines) - 1) * line_height + 4,
        )
        right = min(
            image_width - 1,
            x1 + max(width for (width, _), _ in sizes) + 10,
        )
        cv2.rectangle(frame, (x1, top), (right, bottom), (20, 20, 20), -1)
        for index, line in enumerate(lines):
            cv2.putText(
                frame,
                line,
                (x1 + 5, start_y + index * line_height),
                font,
                scale,
                (255, 255, 255),
                thickness,
                cv2.LINE_AA,
            )


# Build the root command-line parser.
def _build_parser() -> argparse.ArgumentParser:
    """Build the root parser; the social-context command is the default."""
    parser = argparse.ArgumentParser(
        description="Run the social-context video application."
    )
    parser.add_argument(
        "--device",
        choices=SUPPORTED_DEVICES,
        default="auto",
        help="Execution device: auto (default), cpu, cuda, or cuda:0.",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=DEFAULT_VIDEO,
        help="Input video path.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Root directory for video-run outputs.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        help="Limit processed frames for a quick functionality test.",
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=("social-context",),
        default="social-context",
        help="Command to run; defaults to social-context.",
    )
    return parser


# Parse and validate the command-line arguments.
def _parse_options(argv: Sequence[str] | None) -> tuple[str, GPCommandLineOptions]:
    """Parse and validate root options before changing the working directory."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be a positive integer")

    # Resolve paths while the caller's original working directory is intact.
    video_path = args.video.expanduser().resolve()
    if not video_path.is_file():
        parser.error(f"Video not found: {video_path}")
    output_root = args.output.expanduser().resolve()
    options = GPCommandLineOptions(
        video_path=video_path,
        output_root=output_root,
        device=args.device,
        max_frames=args.max_frames,
    )
    return args.command, options


# Run scene and social-context inference in one video pass.
def _run_social_context(options: GPCommandLineOptions, device_info: DeviceInfo) -> int:
    """Run scene and social-context inference in one frame-processing pass."""
    import cv2

    from activity import load_activity_classifier
    from scene_classifier import DEFAULT_MODEL_PATH, load_scene_classifier
    from social_context import settings as config
    from social_context.outputs.run_results import (
        gp_prepare_browser_video,
        gp_report_video_run,
    )
    from social_context.run_social_context import build_social_context_session
    from social_context.runtime.frame_processing import gp_empty_view
    from social_context.runtime.video_io import gp_probe_video
    from social_context.runtime.video_runner import (
        GPVideoRecorder,
        GPVideoRunOptions,
    )
    from social_context.visualization.rendering import gp_render_video_frame

    if isinstance(SCENE_SAMPLE_EVERY_N_FRAMES, bool) or SCENE_SAMPLE_EVERY_N_FRAMES < 1:
        raise ValueError("SCENE_SAMPLE_EVERY_N_FRAMES must be a positive integer.")

    # Load activity before opening the video; model-loading failures are fatal.
    activity_classifier = load_activity_classifier(device_info.device)
    video_info = gp_probe_video(options.video_path, config.GP_FPS_OVERRIDE)
    run_options = GPVideoRunOptions(
        video_path=options.video_path,
        output_root=options.output_root,
        start_seconds=config.GP_START_SECONDS,
        end_seconds=config.GP_END_SECONDS,
        frame_stride=config.GP_FRAME_STRIDE,
        max_frames=options.max_frames,
        fps_override=config.GP_FPS_OVERRIDE,
        save_video=config.GP_SAVE_VIDEO,
        stop_on_error=config.GP_STOP_ON_ERROR,
    )

    # Load the lightweight classifier first; model-loading failures are fatal.
    scene_classifier = load_scene_classifier(device_info.device)
    session = None
    recorder = None
    capture = None
    last_prediction = None
    last_visuals = None
    last_frame_bgr = None
    normal_exit = False
    stop_reason = "eof_or_decode_end"
    scene_state = _SceneDisplayState(SCENE_SMOOTHING_WINDOW)

    try:
        session = build_social_context_session(options, device_info, video_info)
        session.settings_snapshot.update(
            GP_SCENE_MODEL_PATH=DEFAULT_MODEL_PATH,
            GP_SCENE_CLASSES=list(scene_classifier.classes),
            GP_SCENE_SAMPLE_EVERY_N_FRAMES=SCENE_SAMPLE_EVERY_N_FRAMES,
            GP_SCENE_SMOOTHING_WINDOW=SCENE_SMOOTHING_WINDOW,
            GP_FINAL_OUTPUT_MAX_WIDTH=FINAL_OUTPUT_MAX_WIDTH,
        )
        recorder = GPVideoRecorder(
            options=run_options,
            settings_snapshot=session.settings_snapshot,
            device=str(device_info.device),
            gpu_name=device_info.gpu_name,
            video_info=video_info,
        )
        capture = cv2.VideoCapture(video_info["path"])
        if not capture.isOpened():
            raise RuntimeError("Input video could not be reopened.")

        fps = video_info["fps"]
        first_frame = math.ceil(run_options.start_seconds * fps - 1e-9)
        end_frame = (
            None
            if run_options.end_seconds is None
            else math.ceil(run_options.end_seconds * fps - 1e-9)
        )
        processed_frames = 0

        frame_index = 0
        while True:
            if (
                run_options.max_frames is not None
                and processed_frames >= run_options.max_frames
            ):
                stop_reason = "max_frames"
                break
            if end_frame is not None and frame_index >= end_frame:
                stop_reason = "end_seconds"
                break

            ok, frame = capture.read()
            if not ok:
                reported_count = video_info["frame_count_reported"]
                if reported_count and frame_index < reported_count - 1:
                    stop_reason = "early_decode_end"
                break
            if frame_index < first_frame:
                frame_index += 1
                continue
            if (frame_index - first_frame) % run_options.frame_stride:
                frame_index += 1
                continue

            timestamp = frame_index / fps
            bgr = _resize_for_processing(frame, config.GP_MAX_IMAGE_SIDE)
            del frame

            if processed_frames % SCENE_SAMPLE_EVERY_N_FRAMES == 0:
                try:
                    scene_state.update(scene_classifier.predict(bgr))
                except Exception:
                    # A scene failure does not stop social-context processing.
                    pass

            session.state["partial_prediction"] = None
            pipeline_error = None
            try:
                prediction, visuals = session.process_frame(
                    bgr,
                    timestamp,
                    frame_index,
                )
            except Exception as error:
                # Preserve the existing partial-run behavior for social-context errors.
                pipeline_error = error
                prediction = session.state["partial_prediction"] or gp_empty_view(
                    frame_index,
                    timestamp,
                    bgr.shape[:2],
                )
                prediction.update(
                    status="error",
                    reason=f"{type(error).__name__}: {error}",
                )
                visuals = {"rgb": cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)}

            # JSON receives the latest raw model prediction, never the smoothed label.
            _classify_observed_groups(bgr, prediction, activity_classifier)
            prediction["scene"] = scene_state.raw_scene_for_json()
            prediction["output_frame_index"] = None

            rendered = None
            if run_options.save_video or config.GP_SHOW_LAST_FRAME:
                rendered = gp_render_video_frame(prediction, visuals)
                _draw_activity_overlay(rendered, prediction)
                _draw_scene_overlay(rendered, scene_state)
                rendered = _resize_final_output(rendered)
                if run_options.save_video:
                    recorder.write_rendered_frame(rendered, prediction)
                last_frame_bgr = rendered.copy()

            recorder.write_prediction(prediction)
            processed_frames += 1
            last_prediction, last_visuals = prediction, visuals

            if pipeline_error is not None and run_options.stop_on_error:
                stop_reason = "model_or_pipeline_error"
                raise pipeline_error

            frame_index += 1

        normal_exit = True
    except KeyboardInterrupt:
        stop_reason = "interrupted"
    except Exception as error:
        if stop_reason != "model_or_pipeline_error":
            stop_reason = f"error: {type(error).__name__}: {error}"
        raise
    finally:
        if capture is not None:
            capture.release()
        if recorder is not None:
            run = recorder.finish(
                normal_exit=normal_exit,
                stop_reason=stop_reason,
                last_prediction=last_prediction,
                last_visuals=last_visuals,
                last_frame_bgr=last_frame_bgr,
            )
        else:
            run = None
        if session is not None:
            session.close()

    assert run is not None
    gp_report_video_run(run)
    gp_prepare_browser_video(
        run,
        prepare_browser_video=config.GP_PREPARE_BROWSER_VIDEO,
    )
    if config.GP_SHOW_LAST_FRAME:
        _show_last_frame(run)
    return 0


# Display the final rendered frame when preview mode is enabled.
def _show_last_frame(run) -> None:
    """Display the final frame exactly as it was written by the main loop."""
    last_frame = run.get("last_frame_bgr")
    if last_frame is None:
        return

    import cv2
    import matplotlib.pyplot as plt

    plt.figure(figsize=(16, 8))
    plt.imshow(cv2.cvtColor(last_frame, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    plt.show()
    plt.close()


# Dispatch the selected command and return its exit status.
def main(argv: Sequence[str] | None = None) -> int:
    """Run the selected application command and return its exit status."""
    try:
        command, options = _parse_options(argv)
        if command == "social-context":
            device_info = select_device(options.device)
            print(
                f"Using {device_info.device}: "
                f"{device_info.gpu_name or 'CPU'} "
                f"({device_info.backend})",
                flush=True,
            )
            return _run_social_context(options, device_info)
        raise ValueError(f"Unsupported device command: {command}")
    except (ImportError, KeyError, OSError, RuntimeError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
