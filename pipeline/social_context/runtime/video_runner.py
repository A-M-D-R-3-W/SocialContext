"""Record outputs for the application's externally-owned video loop."""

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
from pathlib import Path
from typing import Any, Mapping

import cv2
import numpy as np
import torch

from ..outputs.prediction_exports import GP_FRAME_FIELDS, gp_frame_summary, gp_json_safe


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


class GPVideoRecorder:
    """Persist per-frame results while ``main.py`` owns video processing."""

    def __init__(
        self,
        *,
        options: GPVideoRunOptions,
        settings_snapshot: Mapping[str, Any],
        device: str,
        gpu_name: str | None,
        video_info: Mapping[str, Any],
    ) -> None:
        gp_validate_video_settings(options, settings_snapshot)
        self.options = options
        self.settings_snapshot = dict(settings_snapshot)
        self.device = device
        self.gpu_name = gpu_name
        self.video_info = dict(video_info)
        self.output_fps = self.video_info["fps"] / options.frame_stride
        self.last_run: VideoRun | None = None
        self._writer = None
        self._output_size: tuple[int, int] | None = None
        self._finished = False

        run_name = (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            + "_"
            + uuid.uuid4().hex[:8]
        )
        self.output_dir = (
            Path(options.output_root).expanduser().resolve() / run_name
        )
        self.output_dir.mkdir(parents=True)
        self.paths = {
            "video": self.output_dir / "stabilized.mp4",
            "predictions": self.output_dir / "predictions.jsonl",
            "metrics": self.output_dir / "frame_metrics.csv",
            "manifest": self.output_dir / "run_manifest.json",
        }
        self._predictions_file = self.paths["predictions"].open(
            "w", encoding="utf-8"
        )
        self._summary_file = self.paths["metrics"].open(
            "w", newline="", encoding="utf-8"
        )
        self._summary_writer = csv.DictWriter(
            self._summary_file,
            fieldnames=GP_FRAME_FIELDS,
        )
        self._summary_writer.writeheader()
        self.manifest = self._new_manifest()
        self._write_manifest()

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

    def _new_manifest(self) -> dict[str, Any]:
        options = self.options
        first_frame = math.ceil(options.start_seconds * self.video_info["fps"] - 1e-9)
        end_frame = (
            None
            if options.end_seconds is None
            else math.ceil(options.end_seconds * self.video_info["fps"] - 1e-9)
        )
        packages = {}
        for package in (
            "ultralytics", "torch", "numpy", "opencv-python",
            "opencv-python-headless", "lap", "scipy",
        ):
            with suppress(importlib.metadata.PackageNotFoundError):
                packages[package] = importlib.metadata.version(package)
        return {
            "schema_version": 4,
            "input": self.video_info,
            "settings": self._manifest_settings(),
            "packages": packages,
            "python": platform.python_version(),
            "device": self.device,
            "gpu": self.gpu_name,
            "torch_cuda": torch.version.cuda,
            "output_fps": self.output_fps,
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

    def _write_manifest(self) -> None:
        self.paths["manifest"].write_text(
            json.dumps(gp_json_safe(self.manifest), indent=2, allow_nan=False),
            encoding="utf-8",
        )

    def write_rendered_frame(self, rendered: np.ndarray, prediction: dict) -> None:
        """Write one final BGR frame and set its output-frame index."""
        prediction["output_frame_index"] = None
        if not self.options.save_video:
            return

        height, width = rendered.shape[:2]
        size = (width, height)
        if self._writer is None:
            self._writer = cv2.VideoWriter(
                str(self.paths["video"]),
                cv2.VideoWriter_fourcc(*"mp4v"),
                self.output_fps,
                size,
            )
            if not self._writer.isOpened():
                raise RuntimeError(
                    "MP4 writer could not open. Check OpenCV codec support."
                )
            self._output_size = size
            self.manifest["output_size_wh"] = list(size)
        elif size != self._output_size:
            raise RuntimeError(
                "Video frame dimensions changed; use a constant-size input video."
            )
        self._writer.write(rendered)
        prediction["output_frame_index"] = self.manifest["frames_written"]
        self.manifest["frames_written"] += 1

    def write_prediction(self, prediction: dict) -> None:
        """Write one prediction and its metrics row."""
        self._predictions_file.write(
            json.dumps(gp_json_safe(prediction), allow_nan=False) + "\n"
        )
        self._predictions_file.flush()
        self._summary_writer.writerow(gp_frame_summary(prediction))
        self._summary_file.flush()
        self.manifest["frames_attempted"] += 1
        status = prediction["status"]
        self.manifest["status_counts"].setdefault(status, 0)
        self.manifest["status_counts"][status] += 1
        if (
            self.manifest["frames_attempted"] == 1
            or self.manifest["frames_attempted"] % 10 == 0
        ):
            print(
                f'Processed {self.manifest["frames_attempted"]} frames '
                f'| {status}',
                flush=True,
            )

    def finish(
        self,
        *,
        normal_exit: bool,
        stop_reason: str,
        last_prediction: dict | None,
        last_visuals: dict | None,
        last_frame_bgr: np.ndarray | None,
    ) -> VideoRun:
        """Close output resources and return the completed or partial run."""
        if self._finished:
            assert self.last_run is not None
            return self.last_run

        if self._writer is not None:
            self._writer.release()
        self._predictions_file.close()
        self._summary_file.close()
        if normal_exit and not self.manifest["frames_attempted"]:
            stop_reason = "no_frames_selected_or_decoded"
        self.manifest.update(
            completed=normal_exit and stop_reason not in {
                "early_decode_end", "no_frames_selected_or_decoded",
            },
            stop_reason=stop_reason,
            paths={name: str(path) for name, path in self.paths.items()},
        )
        self._write_manifest()
        self.last_run = {
            "output_dir": self.output_dir,
            "paths": self.paths,
            "manifest": self.manifest,
            "last_prediction": last_prediction,
            "last_visuals": last_visuals,
            "last_frame_bgr": last_frame_bgr,
        }
        self._finished = True
        return self.last_run
