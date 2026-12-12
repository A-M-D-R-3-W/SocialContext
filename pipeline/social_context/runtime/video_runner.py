"""Write per-video predictions, metrics, annotated video, and run manifests."""

from __future__ import annotations

import csv
import importlib.metadata
import json
import math
import platform
import uuid
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import count
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

import cv2
import numpy as np
import torch

from .frame_processing import gp_empty_view, gp_new_video_state, gp_resize_video_frame
from ..outputs.prediction_exports import GP_FRAME_FIELDS, gp_frame_summary, gp_json_safe
from ..visualization.rendering import gp_render_video_frame
from .video_io import gp_probe_video

if TYPE_CHECKING:
    from .frame_processing import GPFrameProcessor
    from ..inference.scene_classifier import GPSceneClassifier


VideoRun = dict[str, Any]


@dataclass
class GPVideoRunOptions:
    """Select source frames and outputs; times are source-video seconds."""

    video_path: Path
    output_root: Path
    start_seconds: float
    end_seconds: float | None
    frame_stride: int
    max_frames: int | None
    fps_override: float | None
    save_video: bool
    stop_on_error: bool


def gp_validate_video_settings(
    options: GPVideoRunOptions,
    settings_snapshot: Mapping[str, Any],
) -> None:
    """Validate raw settings before serializing them into the run manifest."""
    for name, value in (
        ("GP_FRAME_STRIDE", options.frame_stride),
        ("GP_MAX_FRAMES", options.max_frames),
    ):
        if name == "GP_MAX_FRAMES" and value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")

    if not math.isfinite(options.start_seconds) or options.start_seconds < 0:
        raise ValueError("GP_START_SECONDS must be finite and nonnegative.")
    if options.end_seconds is not None and (
        not math.isfinite(options.end_seconds)
        or options.end_seconds <= options.start_seconds
    ):
        raise ValueError("GP_END_SECONDS must exceed GP_START_SECONDS.")

    for bounds in (
        settings_snapshot["GP_TOPDOWN_X_LIMITS"],
        settings_snapshot["GP_TOPDOWN_Y_LIMITS"],
    ):
        if len(bounds) != 2 or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
            raise ValueError("Top-down bounds must be finite (min, max) pairs.")

    track_lost_seconds = settings_snapshot["GP_TRACK_LOST_SECONDS"]
    group_hold_seconds = settings_snapshot["GP_GROUP_HOLD_SECONDS"]
    group_join_seconds = settings_snapshot["GP_GROUP_JOIN_SECONDS"]
    group_min_observations = settings_snapshot["GP_GROUP_MIN_OBSERVATIONS"]
    group_id_hold_seconds = settings_snapshot["GP_GROUP_ID_HOLD_SECONDS"]
    if not (
        0 < track_lost_seconds < math.inf
        and 0 <= group_hold_seconds <= track_lost_seconds
        and 0 <= group_join_seconds < math.inf
        and isinstance(group_min_observations, int)
        and group_min_observations >= 1
        and 0 < group_id_hold_seconds < math.inf
    ):
        raise ValueError("Invalid tracking or group-memory settings.")

    filter_reset_seconds = settings_snapshot["GP_FILTER_RESET_SECONDS"]
    intrinsics_jump_ratio = settings_snapshot["GP_K_JUMP_RATIO"]
    normal_reset_degrees = settings_snapshot["GP_NORMAL_RESET_DEG"]
    min_plane_support = settings_snapshot["GP_STAB_MIN_PLANE_SUPPORT"]
    grid_multiplier = settings_snapshot["GP_STAB_GRID_MULTIPLIER"]
    if not (
        filter_reset_seconds > 0
        and intrinsics_jump_ratio > 1
        and 0 < normal_reset_degrees < 90
        and 0 < min_plane_support <= 1
        and grid_multiplier > 0
    ):
        raise ValueError("Invalid stabilization settings.")

    facing_degrees = settings_snapshot["GP_GROUP_FACING_DEG"]
    back_to_back_degrees = settings_snapshot["GP_GROUP_BACK_TO_BACK_DEG"]
    same_direction_degrees = settings_snapshot["GP_GROUP_SAME_DIRECTION_DEG"]
    if not (
        0 <= facing_degrees < back_to_back_degrees <= 180
        and 0 <= same_direction_degrees <= 180
    ):
        raise ValueError(
            "Require 0 <= facing < back-to-back <= 180 and same-direction in [0, 180]."
        )

    output_max_width = settings_snapshot["GP_OUTPUT_MAX_WIDTH"]
    if output_max_width is not None and (
        not isinstance(output_max_width, int) or output_max_width < 320
    ):
        raise ValueError("GP_OUTPUT_MAX_WIDTH must be None or an integer of at least 320.")


class GPVideoRunner:
    """Own video I/O and retain partial results in ``last_run`` after failures."""

    def __init__(
        self,
        *,
        frame_processor: GPFrameProcessor,
        scene_classifier: GPSceneClassifier,
        options: GPVideoRunOptions,
        settings_snapshot: Mapping[str, Any],
        device: str,
        gpu_name: str | None,
    ) -> None:
        self.frame_processor = frame_processor
        self.scene_classifier = scene_classifier
        self.options = options
        self.settings_snapshot = dict(settings_snapshot)
        self.device = device
        self.gpu_name = gpu_name
        self.last_run: VideoRun | None = None

    def _manifest_settings(self) -> dict[str, Any]:
        settings = {}
        supported_types = (str, int, float, bool, tuple, list, dict, Path, type(None))
        for name, value in self.settings_snapshot.items():
            if not name.startswith("GP_"):
                continue
            if name in {"GP_BODY_WORKER_SOURCE", "GP_FRAME_FIELDS"}:
                continue
            if isinstance(value, supported_types):
                settings[name] = gp_json_safe(value)
        return settings

    def run(self) -> VideoRun:
        """Write a run, returning partial results on interruption.

        Other errors propagate after saving the manifest and available outputs.
        Preflight errors occur before ``last_run`` is updated.
        """
        options = self.options
        gp_validate_video_settings(options, self.settings_snapshot)
        info = gp_probe_video(options.video_path, options.fps_override)
        fps = info["fps"]
        first_frame = math.ceil(options.start_seconds * fps - 1e-9)
        end_frame = (
            None
            if options.end_seconds is None
            else math.ceil(options.end_seconds * fps - 1e-9)
        )
        output_fps = fps / options.frame_stride
        state = gp_new_video_state(output_fps)

        run_name = (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            + "_"
            + uuid.uuid4().hex[:8]
        )
        output_dir = Path(options.output_root).expanduser().resolve() / run_name
        output_dir.mkdir(parents=True)
        paths = {
            "video": output_dir / "stabilized.mp4",
            "predictions": output_dir / "predictions.jsonl",
            "metrics": output_dir / "frame_metrics.csv",
            "manifest": output_dir / "run_manifest.json",
        }
        packages = {}
        for package in (
            "ultralytics", "torch", "numpy", "opencv-python",
            "opencv-python-headless", "lap", "scipy",
        ):
            with suppress(importlib.metadata.PackageNotFoundError):
                packages[package] = importlib.metadata.version(package)
        manifest = {
            "schema_version": 4,
            "input": info,
            "settings": self._manifest_settings(),
            "packages": packages,
            "python": platform.python_version(),
            "device": self.device,
            "gpu": self.gpu_name,
            "torch_cuda": torch.version.cuda,
            "output_fps": output_fps,
            "video_codec": "mp4v",
            "audio_included": False,
            "timestamp_basis": "source frame index / effective input fps; CFR assumption",
            "identity_scope": "video_run",
            "units": "scene_relative",
            "geometry": "DA3 predicted intrinsics and per-frame ground plane",
            "tracker": (
                "BoT-SORT, image space, sparse optical flow GMC, no ReID; "
                "raw detections retained"
            ),
            "group_memory": (
                "source-time pair hysteresis and one-to-one shared-track identity matching"
            ),
            "json_schema_note": (
                "One stabilized result per frame. Instantaneous groups precede temporal "
                "membership. Measurement fields are filter inputs."
            ),
            "video_layout": "stabilized camera overlay and stabilized top-down map",
            "scale_policy": (
                "floor-median units followed by causal relative plane-distance filtering"
            ),
            "first_source_frame": first_frame,
            "source_end_frame_exclusive": end_frame,
            "frames_attempted": 0,
            "frames_written": 0,
            "status_counts": {"ok": 0, "skipped": 0, "error": 0},
            "completed": False,
            "stop_reason": "initializing",
        }
        paths["manifest"].write_text(
            json.dumps(gp_json_safe(manifest), indent=2, allow_nan=False),
            encoding="utf-8",
        )
        capture = writer = None
        last_prediction = last_visuals = None
        stop_reason = "eof_or_decode_end"
        normal_exit = False
        try:
            capture = cv2.VideoCapture(info["path"])
            if not capture.isOpened():
                raise RuntimeError("Input video could not be reopened.")
            with (
                paths["predictions"].open("w", encoding="utf-8") as predictions_file,
                paths["metrics"].open("w", newline="", encoding="utf-8") as summary_file,
            ):
                summary_writer = csv.DictWriter(summary_file, fieldnames=GP_FRAME_FIELDS)
                summary_writer.writeheader()
                for frame_index in count():
                    reached_frame_limit = (
                        options.max_frames is not None
                        and manifest["frames_attempted"] >= options.max_frames
                    )
                    if reached_frame_limit:
                        stop_reason = "max_frames"
                        break
                    if end_frame is not None and frame_index >= end_frame:
                        stop_reason = "end_seconds"
                        break
                    ok, frame = capture.read()
                    if not ok:
                        reported_count = info["frame_count_reported"]
                        if reported_count and frame_index < reported_count - 1:
                            stop_reason = "early_decode_end"
                        break
                    if frame_index < first_frame:
                        continue
                    if (frame_index - first_frame) % options.frame_stride:
                        continue

                    timestamp = frame_index / fps
                    bgr = gp_resize_video_frame(frame)
                    scene = self.scene_classifier.predict(frame)
                    del frame
                    state["partial_prediction"] = None
                    pipeline_error = None
                    try:
                        prediction, visuals = self.frame_processor.process_frame(
                            bgr, timestamp, frame_index, state
                        )
                    except Exception as error:
                        # Record the failed frame before applying stop_on_error.
                        pipeline_error = error
                        prediction = state["partial_prediction"] or gp_empty_view(
                            frame_index, timestamp, bgr.shape[:2]
                        )
                        prediction.update(
                            status="error", reason=f"{type(error).__name__}: {error}"
                        )
                        visuals = {"rgb": cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)}

                    prediction["scene"] = scene
                    prediction["output_frame_index"] = None
                    if options.save_video:
                        rendered = gp_render_video_frame(prediction, visuals)
                        height, width = rendered.shape[:2]
                        size = (width, height)
                        if writer is None:
                            writer = cv2.VideoWriter(
                                str(paths["video"]),
                                cv2.VideoWriter_fourcc(*"mp4v"),
                                output_fps,
                                size,
                            )
                            if not writer.isOpened():
                                raise RuntimeError(
                                    "MP4 writer could not open. Check OpenCV codec support."
                                )
                            manifest["output_size_wh"] = list(size)
                            output_size = size
                        elif size != output_size:
                            raise RuntimeError(
                                "Video frame dimensions changed; use a constant-size input video."
                            )
                        writer.write(rendered)
                        del rendered
                        prediction["output_frame_index"] = manifest["frames_written"]
                        manifest["frames_written"] += 1

                    predictions_file.write(
                        json.dumps(gp_json_safe(prediction), allow_nan=False) + "\n"
                    )
                    predictions_file.flush()
                    summary_writer.writerow(gp_frame_summary(prediction))
                    summary_file.flush()
                    manifest["frames_attempted"] += 1
                    manifest["status_counts"][prediction["status"]] += 1
                    if (
                        manifest["frames_attempted"] == 1
                        or manifest["frames_attempted"] % 10 == 0
                    ):
                        print(
                            f'Processed {manifest["frames_attempted"]} frames '
                            f'| {prediction["status"]}',
                            flush=True,
                        )
                    last_prediction, last_visuals = prediction, visuals
                    if pipeline_error is not None and options.stop_on_error:
                        stop_reason = "model_or_pipeline_error"
                        raise pipeline_error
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
            if writer is not None:
                writer.release()
            if normal_exit and not manifest["frames_attempted"]:
                stop_reason = "no_frames_selected_or_decoded"
            manifest.update(
                completed=normal_exit and stop_reason not in {
                    "early_decode_end", "no_frames_selected_or_decoded",
                },
                stop_reason=stop_reason,
                paths={name: str(path) for name, path in paths.items()},
            )
            paths["manifest"].write_text(
                json.dumps(gp_json_safe(manifest), indent=2, allow_nan=False),
                encoding="utf-8",
            )
            run_result = {
                "output_dir": output_dir,
                "paths": paths,
                "manifest": manifest,
                "last_prediction": last_prediction,
                "last_visuals": last_visuals,
            }
            self.last_run = run_result
        return run_result
