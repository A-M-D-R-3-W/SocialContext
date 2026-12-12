# -*- coding: utf-8 -*-
"""Run the social-context video pipeline from the command line.

Adapted from YOLO26_SocialContextPipeline_Simplified.ipynb:
https://colab.research.google.com/drive/1bJUjwb-lWgoBWuAhBrD1KOs0-rXXegbC
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Sequence

from .runtime.runtime_setup import (
    gp_configure_runtime,
    gp_parse_runtime_options,
    gp_select_device,
)

if TYPE_CHECKING:
    from .inference.ground_segmentation import GPGroundSegmenter
    from .runtime.video_runner import VideoRun


def _preview_ground(segmenter: GPGroundSegmenter, video_path: str) -> None:
    import cv2
    import matplotlib.pyplot as plt

    from .visualization.drawing import color_mask

    capture = cv2.VideoCapture(video_path)
    try:
        ok, bgr = capture.read()
    finally:
        capture.release()
    if not ok:
        raise RuntimeError("Could not decode preview frame.")

    visible, inferred = segmenter.predict_masks(bgr)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb = color_mask(rgb, visible, [0, 255, 0])
    rgb = color_mask(rgb, inferred, [255, 165, 0])
    plt.figure(figsize=(12, 7))
    plt.imshow(rgb)
    plt.title("First frame: visible ground (green), inferred ground (orange)")
    plt.axis("off")
    plt.show()
    plt.close()


def _show_last_frame(run: VideoRun) -> None:
    if run.get("last_prediction") is None:
        return

    import cv2
    import matplotlib.pyplot as plt

    from .visualization.rendering import gp_render_video_frame

    bgr = gp_render_video_frame(run["last_prediction"], run["last_visuals"])
    plt.figure(figsize=(16, 8))
    plt.imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    plt.show()
    plt.close()


def main(argv: Sequence[str] | None = None) -> VideoRun:
    """Configure the cache environment/cwd, execute a video, and return its results."""
    workdir = Path(__file__).resolve().parents[1]
    command_line = gp_parse_runtime_options(workdir, argv)
    cache_root = gp_configure_runtime(workdir)

    # Model imports must follow cache/environment setup.
    import numpy as np

    from .analysis import grouping
    from . import settings as config
    from .inference.body_orientation_worker import gp_setup_body_orientation
    from .runtime.frame_processing import GPFrameProcessor
    from .inference.ground_segmentation import GPGroundSegmenter
    from .runtime.model_sources import gp_prepare_da3_source
    from .inference.person_detection import GPPersonDetector
    from .outputs.run_results import gp_prepare_browser_video, gp_report_video_run
    from .inference.scene_classifier import GPSceneClassifier
    from .runtime.video_io import gp_probe_video
    from .runtime.video_runner import GPVideoRunOptions, GPVideoRunner

    device, gpu_name = gp_select_device(command_line.device)
    print(f"Using {device}: {gpu_name or 'CPU'}", flush=True)
    ground_segmenter = GPGroundSegmenter(device, config.GP_GROUND_WEIGHTS)
    video_info = gp_probe_video(command_line.video_path, config.GP_FPS_OVERRIDE)
    if config.GP_PREVIEW_GROUND:
        _preview_ground(ground_segmenter, video_info["path"])

    # DA3 is imported from its pinned checkout, not an installed package.
    gp_prepare_da3_source(cache_root)
    from .inference.depth_estimation import GPDepthEstimator

    if config.GP_PERSON_ANCHOR not in {"bbox", "ankles"}:
        raise ValueError('GP_PERSON_ANCHOR must be "bbox" or "ankles".')
    if not np.isfinite(config.GP_PERSONAL_SPACE_K) or config.GP_PERSONAL_SPACE_K <= 0:
        raise ValueError("GP_PERSONAL_SPACE_K must be positive.")

    depth_estimator = GPDepthEstimator(device, config.GP_DA3_WEIGHTS)
    person_detector = GPPersonDetector(device, config.GP_POSE_WEIGHTS)
    scene_classifier = GPSceneClassifier(device, config.GP_SCENE_MODEL_PATH)
    body_cache = cache_root / "jointbdoe"
    body_half = device.type == "cuda"
    body_worker = gp_setup_body_orientation(
        body_cache, device=str(device), half=body_half,
    )
    try:
        frame_processor = GPFrameProcessor(
            ground_segmenter=ground_segmenter,
            depth_estimator=depth_estimator,
            person_detector=person_detector,
            body_worker=body_worker,
        )
        run_options = GPVideoRunOptions(
            video_path=command_line.video_path,
            output_root=command_line.output_root,
            start_seconds=config.GP_START_SECONDS,
            end_seconds=config.GP_END_SECONDS,
            frame_stride=config.GP_FRAME_STRIDE,
            max_frames=command_line.max_frames,
            fps_override=config.GP_FPS_OVERRIDE,
            save_video=config.GP_SAVE_VIDEO,
            stop_on_error=config.GP_STOP_ON_ERROR,
        )
        # Post-run preview/playback flags were never included in run manifests.
        run_settings = {
            name: value
            for module in (config, grouping)
            for name, value in vars(module).items()
            if name.startswith("GP_")
            and name not in {"GP_PREPARE_BROWSER_VIDEO", "GP_SHOW_LAST_FRAME"}
        }
        run_settings.update(
            GP_WORKDIR=workdir,
            GP_VIDEO_PATH=command_line.video_path,
            GP_OUTPUT_ROOT=command_line.output_root,
            GP_DEVICE=str(device),
            GP_CACHE_ROOT=cache_root,
            GP_MAX_FRAMES=command_line.max_frames,
            GP_BODY_HALF=body_half,
            GP_BODY_CACHE=body_cache,
            GP_SCENE_CLASSES=scene_classifier.classes,
        )
        runner = GPVideoRunner(
            frame_processor=frame_processor,
            scene_classifier=scene_classifier,
            options=run_options,
            settings_snapshot=run_settings,
            device=str(device),
            gpu_name=gpu_name,
        )
        run = runner.run()
    finally:
        if body_worker is not None:
            body_worker.close()

    gp_report_video_run(run)
    gp_prepare_browser_video(
        run, prepare_browser_video=config.GP_PREPARE_BROWSER_VIDEO,
    )
    if config.GP_SHOW_LAST_FRAME:
        _show_last_frame(run)
    return run
