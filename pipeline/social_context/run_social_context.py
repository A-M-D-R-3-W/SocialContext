"""Build the social-context models used by the application's frame loop."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .runtime.runtime_setup import gp_configure_runtime

if TYPE_CHECKING:
    from device import DeviceInfo
    from main import GPCommandLineOptions


def _preview_ground(segmenter, video_path: str) -> None:
    """Preview the first ground-segmentation result before processing."""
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


@dataclass
class GPSocialContextSession:
    """Hold stateful social-context models for one video run."""

    frame_processor: Any
    state: dict[str, Any]
    body_worker: Any
    settings_snapshot: dict[str, Any]
    cache_root: Path

    def process_frame(
        self,
        bgr,
        timestamp_s: float,
        frame_index: int,
    ):
        """Process one already-selected and already-resized BGR frame."""
        return self.frame_processor.process_frame(
            bgr,
            timestamp_s,
            frame_index,
            self.state,
        )

    def close(self) -> None:
        """Release resources owned by the social-context models."""
        if self.body_worker is not None:
            self.body_worker.close()

    def __enter__(self) -> "GPSocialContextSession":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


def build_social_context_session(
    options: "GPCommandLineOptions",
    device_info: "DeviceInfo",
    video_info: dict[str, Any],
) -> GPSocialContextSession:
    """Build social-context models without opening or writing the video."""
    workdir = Path(__file__).resolve().parents[1]
    cache_root = gp_configure_runtime(workdir)

    # Model imports must follow cache/environment setup.
    import numpy as np

    from . import settings as config
    from .analysis import grouping
    from .inference.body_orientation_worker import gp_setup_body_orientation
    from .inference.ground_segmentation import GPGroundSegmenter
    from .inference.person_detection import GPPersonDetector
    from .runtime.frame_processing import GPFrameProcessor, gp_new_video_state
    from .runtime.model_sources import gp_prepare_da3_source

    device = device_info.device
    gpu_name = device_info.gpu_name
    ground_segmenter = GPGroundSegmenter(device, config.GP_GROUND_WEIGHTS)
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
    body_cache = cache_root / "jointbdoe"
    body_half = device.type == "cuda"
    body_worker = gp_setup_body_orientation(
        body_cache,
        device=str(device),
        half=body_half,
    )
    try:
        frame_processor = GPFrameProcessor(
            ground_segmenter=ground_segmenter,
            depth_estimator=depth_estimator,
            person_detector=person_detector,
            body_worker=body_worker,
        )
    except Exception:
        if body_worker is not None:
            body_worker.close()
        raise

    run_settings = {
        name: value
        for module in (config, grouping)
        for name, value in vars(module).items()
        if name.startswith("GP_")
        and name not in {"GP_PREPARE_BROWSER_VIDEO", "GP_SHOW_LAST_FRAME"}
    }
    run_settings.update(
        GP_WORKDIR=workdir,
        GP_VIDEO_PATH=options.video_path,
        GP_OUTPUT_ROOT=options.output_root,
        GP_DEVICE=str(device),
        GP_BACKEND=device_info.backend,
        GP_REQUESTED_DEVICE=options.device,
        GP_CACHE_ROOT=cache_root,
        GP_MAX_FRAMES=options.max_frames,
        GP_BODY_HALF=body_half,
        GP_BODY_CACHE=body_cache,
    )
    output_fps = video_info["fps"] / config.GP_FRAME_STRIDE
    return GPSocialContextSession(
        frame_processor=frame_processor,
        state=gp_new_video_state(output_fps),
        body_worker=body_worker,
        settings_snapshot=run_settings,
        cache_root=cache_root,
    )
