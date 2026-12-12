# -*- coding: utf-8 -*-
"""Local runner adapted from YOLO26_SocialContextPipeline_Simplified.ipynb.

Original file is located at
    https://colab.research.google.com/drive/1bJUjwb-lWgoBWuAhBrD1KOs0-rXXegbC

# Group estimation (stabilized)

## 1. Setup

### 1.1 Working folder
"""

from pathlib import Path
import argparse
import os

GP_WORKDIR = Path(__file__).resolve().parent
gp_parser = argparse.ArgumentParser(
    description="Run the social context pipeline locally on CPU or NVIDIA GPU."
)
gp_parser.add_argument(
    "--video", type=Path,
    default=GP_WORKDIR / "video_input/Berkeley Campus Tour - 4m38s-4m50s.mp4",
)
gp_parser.add_argument("--output", type=Path, default=GP_WORKDIR / "video_outputs")
gp_parser.add_argument(
    "--device", default="auto",
    help="auto (default), cpu, or an NVIDIA device such as cuda:0.",
)
gp_parser.add_argument("--max-frames", type=int, help="Limit processed frames for a quick functionality test.")
gp_args = gp_parser.parse_args()
if gp_args.max_frames is not None and gp_args.max_frames < 1:
    gp_parser.error("--max-frames must be a positive integer")

# Resolve user paths before changing directory; model paths are relative to this file.
GP_VIDEO_PATH = gp_args.video.expanduser().resolve()
if not GP_VIDEO_PATH.is_file():
    gp_parser.error(f"Video not found: {GP_VIDEO_PATH}")
GP_OUTPUT_ROOT = gp_args.output.expanduser().resolve()
GP_DEVICE = gp_args.device
GP_CACHE_ROOT = GP_WORKDIR / ".cache"
os.environ.setdefault("HF_HOME", str(GP_CACHE_ROOT / "huggingface"))
os.environ.setdefault("YOLO_CONFIG_DIR", str(GP_CACHE_ROOT / "ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(GP_CACHE_ROOT / "matplotlib"))
os.chdir(GP_WORKDIR)

"""### 1.2 Packages"""

# Run setup.ps1 once before starting the pipeline.

"""### 1.3 Video and filter settings"""

GP_START_SECONDS = 0.0
GP_END_SECONDS = None           # None = full video.
GP_FRAME_STRIDE = 1              # 1 = every frame.
GP_MAX_FRAMES = gp_args.max_frames  # None = no limit.
GP_FPS_OVERRIDE = None           # Only if reported FPS is wrong.

GP_SAVE_VIDEO = True
from settings import (
    GP_DRAW_GROUND,
    GP_DRAW_BUBBLES,
    GP_DRAW_TOPDOWN,
    GP_TOPDOWN_X_LIMITS,
    GP_TOPDOWN_Y_LIMITS,
    GP_TOPDOWN_PANEL_WIDTH,
)
GP_PREVIEW_GROUND = False
GP_STOP_ON_ERROR = True

from settings import GP_TRACK_LOST_SECONDS, GP_TRACK_GMC_METHOD
from grouping import (
    GP_GROUP_JOIN_SECONDS,
    GP_GROUP_MIN_OBSERVATIONS,
    GP_GROUP_HOLD_SECONDS,
    GP_GROUP_ID_HOLD_SECONDS,
)
from grouping import GP_GROUP_COLORS
from settings import (
    GP_DRAW_LOST_TRACKS,
    GP_UNPROJECTED_COLOR,
    GP_HELD_COLOR,
    GP_TOPDOWN_GROUND_TEXTURE,
    GP_TOPDOWN_SHOW_GRID,
)

from settings import (
    GP_STABILIZATION_ENABLED,
    GP_STABILIZE_GEOMETRY,
    GP_SMOOTH_INTRINSICS,
    GP_SMOOTH_PLANE,
    GP_SMOOTH_SCALE,
    GP_SMOOTH_ANCHORS,
    GP_SMOOTH_BOXES,
    GP_SMOOTH_KEYPOINTS,
    GP_SMOOTH_HEADINGS,
    GP_SMOOTH_HEIGHT,
    GP_FILTER_RESET_SECONDS,
    GP_K_MIN_CUTOFF,
    GP_K_JUMP_RATIO,
    GP_NORMAL_MIN_CUTOFF,
    GP_NORMAL_BETA,
    GP_NORMAL_RESET_DEG,
    GP_STAB_MIN_PLANE_SUPPORT,
    GP_SCALE_MIN_CUTOFF,
    GP_SCALE_BETA,
    GP_ANCHOR_MIN_CUTOFF,
    GP_ANCHOR_BETA,
    GP_BOX_MIN_CUTOFF,
    GP_BOX_BETA,
    GP_JOINT_MIN_CUTOFF,
    GP_JOINT_BETA,
    GP_HEADING_MIN_CUTOFF,
    GP_HEADING_BETA,
    GP_HEIGHT_MIN_CUTOFF,
    GP_HEIGHT_BETA,
)
from settings import (
    GP_STAB_GRID_MULTIPLIER,
    GP_STAB_GRID_COLOR,
    GP_OUTPUT_MAX_WIDTH,
)

"""## 2. Ground segmentation

### 2.1 Load model
"""

import matplotlib.pyplot as plt
import numpy as np
import torch

if GP_DEVICE == "auto":
    GP_DEVICE = "cpu"
    if torch.cuda.is_available():
        GP_DEVICE = "cuda:0"
gp_device = torch.device(GP_DEVICE)
gp_gpu_name = None
if gp_device.type == "cuda":
    if torch.version.hip is not None:
        raise ValueError("AMD GPU support is not enabled yet. Use --device cpu.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check your NVIDIA setup or use --device cpu.")
    if gp_device.index is None:
        gp_device = torch.device("cuda:0")
    torch.cuda.set_device(gp_device)
    gp_gpu_name = torch.cuda.get_device_name(gp_device)
elif gp_device.type == "cpu":
    gp_device = torch.device("cpu")
else:
    raise ValueError("Supported devices are auto, cpu, and NVIDIA CUDA devices.")
GP_DEVICE = str(gp_device)
# All models, including the worker, receive this same device selection.
print(f"Using {GP_DEVICE}: {gp_gpu_name or 'CPU'}", flush=True)

from ground_segmentation import GPGroundSegmenter

gp_ground_segmenter = GPGroundSegmenter(gp_device, "yolo26s-sem-ade20k.pt")

"""### 2.2 Check video"""

import cv2


from video_io import gp_probe_video

gp_video_info = gp_probe_video(GP_VIDEO_PATH, GP_FPS_OVERRIDE)

from drawing import color_mask

"""### 2.4 Preview (optional)"""

if GP_PREVIEW_GROUND:
    preview_capture = cv2.VideoCapture(gp_video_info["path"])
    try:
        preview_ok, preview_bgr = preview_capture.read()
    finally:
        preview_capture.release()
    if not preview_ok:
        raise RuntimeError("Could not decode preview frame.")

    visible, inferred = gp_ground_segmenter.predict_masks(preview_bgr)
    preview_rgb = cv2.cvtColor(preview_bgr, cv2.COLOR_BGR2RGB)
    preview_rgb = color_mask(preview_rgb, visible, [0, 255, 0])
    preview_rgb = color_mask(preview_rgb, inferred, [255, 165, 0])
    plt.figure(figsize=(12, 7))
    plt.imshow(preview_rgb)
    plt.title("First frame: visible ground (green), inferred ground (orange)")
    plt.axis("off")
    plt.show()
    plt.close()

"""## 3. Models

### 3.1 Imports
"""

import hashlib

"""### 3.3 DA3 source"""

from model_sources import gp_prepare_da3_source
from settings import GP_DA3_COMMIT

gp_da3_root = gp_prepare_da3_source(GP_CACHE_ROOT)

from depth_estimation import GPDepthEstimator


"""### 3.4 Model settings"""

from settings import GP_GRID_SPACING
from settings import GP_PLANE_TOLERANCE, GP_MAX_RANGE
from settings import GP_MAX_IMAGE_SIDE
GP_DA3_WEIGHTS = "depth-anything/DA3-SMALL"
from settings import GP_DA3_PROCESS_RES, GP_DA3_FLOOR_MEDIAN_Z

GP_POSE_WEIGHTS = "yolo26s-pose.pt"
from settings import GP_PERSON_CONF
from settings import GP_ANKLE_CONF
from settings import GP_KEYPOINT_CONF
from settings import GP_SHOW_SKELETON
from settings import (
    GP_REQUIRE_BOTH_ANKLES,
    GP_PERSON_ANCHOR,
)

from settings import GP_BODY_ENABLED
from settings import GP_BODY_IMGSZ
from settings import GP_BODY_CONF
from settings import (
    GP_BODY_NMS_IOU,
    GP_BODY_MAX_DETECTIONS,
)
from settings import (
    GP_BODY_MATCH_IOU,
    GP_BODY_MATCH_MARGIN,
)
GP_BODY_HALF = gp_device.type == "cuda"
from settings import GP_BODY_ARROW_HEIGHT_FRACTION
from settings import (
    GP_BODY_ARROW_COLOR,
    GP_BODY_CONE_WIDTH_DEG,
)
from settings import GP_BODY_YAW_OFFSET_DEG
from settings import GP_BODY_TIMEOUT_SECONDS
from settings import (
    GP_BODY_REPO_COMMIT,
    GP_BODY_HF_REVISION,
    GP_BODY_WEIGHTS_FILENAME,
    GP_BODY_WEIGHTS_SHA256,
)
GP_BODY_CACHE = GP_CACHE_ROOT / "jointbdoe"

from settings import GP_PERSONAL_SPACE_K
from settings import (
    GP_HEIGHT_MIN_BOX_PX,
    GP_HEIGHT_MIN_SAMPLES,
    GP_HEIGHT_MAD_LIMIT,
    GP_REFERENCE_HEIGHT_FALLBACK,
)

from grouping import (
    GP_GROUP_ORIENTATION_FILTER,
    GP_GROUP_FACING_DEG,
    GP_GROUP_SAME_DIRECTION_DEG,
    GP_GROUP_BACK_TO_BACK_DEG,
    GP_ORIENTATION_REJECTED_COLOR,
    GP_ORIENTATION_UNKNOWN_COLOR,
    GP_INDIVIDUAL_COLOR,
)

if GP_PERSON_ANCHOR not in {"bbox", "ankles"}:
    raise ValueError('GP_PERSON_ANCHOR must be "bbox" or "ankles".')
if not np.isfinite(GP_PERSONAL_SPACE_K) or GP_PERSONAL_SPACE_K <= 0:
    raise ValueError("GP_PERSONAL_SPACE_K must be positive.")

"""### 3.5 Load depth and pose models"""

if (
    "gp_depth_estimator" not in globals()
    or globals().get("gp_loaded_da3_weights") != GP_DA3_WEIGHTS
):
    gp_depth_estimator = GPDepthEstimator(gp_device, GP_DA3_WEIGHTS)
    gp_loaded_da3_weights = GP_DA3_WEIGHTS
else:
    gp_depth_estimator.model = gp_depth_estimator.model.to(gp_device).eval()

from person_detection import GPPersonDetector

if (
    "gp_person_detector" not in globals()
    or globals().get("gp_loaded_pose_weights") != GP_POSE_WEIGHTS
):
    gp_person_detector = GPPersonDetector(gp_device, GP_POSE_WEIGHTS)
    gp_loaded_pose_weights = GP_POSE_WEIGHTS
else:
    gp_person_detector.device = gp_device

"""### 3.6 Scene classifier"""

from scene_classifier import GPSceneClassifier
from settings import (
    GP_SCENE_MODEL_NAME,
    GP_SCENE_RESIZE_SIZE,
    GP_SCENE_INPUT_SIZE,
    GP_SCENE_MEAN,
    GP_SCENE_STD,
)

GP_SCENE_MODEL_PATH = Path("models/resnet18_scene_classifier.pth")
gp_scene_classifier = GPSceneClassifier(gp_device, GP_SCENE_MODEL_PATH)
GP_SCENE_CLASSES = gp_scene_classifier.classes

"""## 5. Body orientation

### 5.1 Worker code
"""

from body_orientation_worker_source import GP_BODY_WORKER_SOURCE

"""### 5.2 Worker setup"""

from body_orientation_worker import gp_setup_body_orientation

"""## 6. Rendering"""

from rendering import gp_render_video_frame

"""## 7. Video

### 7.1 Start worker

The worker runs in a subprocess to isolate JointBDOE's legacy model imports.
"""

gp_body_config = (
    GP_BODY_ENABLED, GP_BODY_REPO_COMMIT, GP_BODY_HF_REVISION,
    GP_BODY_WEIGHTS_FILENAME, GP_BODY_WEIGHTS_SHA256,
    GP_BODY_IMGSZ, GP_BODY_HALF, GP_BODY_CACHE, GP_DEVICE,
    hashlib.sha256(GP_BODY_WORKER_SOURCE.encode()).hexdigest(),
)
gp_existing_worker = globals().get("gp_body_worker")
gp_worker_running = gp_existing_worker is not None and gp_existing_worker.process.poll() is None
if gp_body_config != globals().get("gp_loaded_body_config") or (GP_BODY_ENABLED and not gp_worker_running):
    if gp_existing_worker is not None:
        gp_existing_worker.close()
    gp_body_worker = gp_setup_body_orientation(GP_BODY_CACHE, device=GP_DEVICE, half=GP_BODY_HALF)
    gp_loaded_body_config = gp_body_config

"""### 7.2 Tracking and filters

Group IDs/colors follow a continuing core of at least **two person track IDs**.
Identity is remembered for `GP_GROUP_ID_HOLD_SECONDS = 3.0` after a group was last
active, so a brief orientation/projection gap does not allocate a fresh ID.
This does not extend `GP_GROUP_HOLD_SECONDS` or change join/leave evidence.
Matches are one-to-one: splits and merges keep only one current ID per group;
a larger shared core is preferred. In a tie, the existing deterministic matching
chooses one continuation. New unrelated groups get new IDs, and expired IDs are
not recycled. Person-tracker ID changes can still break group continuity.

Group colors exclude red/orange. A currently orientation-rejected person is
red in both views, including during the existing short membership hold.
Pending/nonmembers use neutral gray instead of a frame-local candidate color.
"""

from frame_processing import GPFrameProcessor

gp_frame_processor = GPFrameProcessor(
    ground_segmenter=gp_ground_segmenter,
    depth_estimator=gp_depth_estimator,
    person_detector=gp_person_detector,
    body_worker=gp_body_worker,
)

"""### 7.4 Processing and exports"""

from video_runner import GPVideoRunOptions, GPVideoRunner

"""### 7.5 Run video

Pass `--max-frames 10` for a quick test.
"""

gp_run_options = GPVideoRunOptions(
    video_path=GP_VIDEO_PATH,
    output_root=GP_OUTPUT_ROOT,
    start_seconds=GP_START_SECONDS,
    end_seconds=GP_END_SECONDS,
    frame_stride=GP_FRAME_STRIDE,
    max_frames=GP_MAX_FRAMES,
    fps_override=GP_FPS_OVERRIDE,
    save_video=GP_SAVE_VIDEO,
    stop_on_error=GP_STOP_ON_ERROR,
)
# Preserve raw configuration for validation; the runner serializes manifest settings.
gp_run_settings = {
    name: value for name, value in globals().items() if name.startswith("GP_")
}
gp_video_runner = GPVideoRunner(
    frame_processor=gp_frame_processor,
    scene_classifier=gp_scene_classifier,
    options=gp_run_options,
    settings_snapshot=gp_run_settings,
    device=GP_DEVICE,
    gpu_name=gp_gpu_name,
)

try:
    gp_video_run = gp_video_runner.run()
finally:
    # Keep partial results available if run() raises.
    if gp_video_runner.last_run is not None:
        gp_video_run = gp_video_runner.last_run
    if gp_body_worker is not None:
        gp_body_worker.close()

"""## 8. Results

The run manifest records the inputs, settings, and completion status. Frame summaries and predictions contain the tracking and geometry results.
"""

from run_results import gp_report_video_run, gp_prepare_browser_video

gp_report_video_run(gp_video_run)

"""## 9. Browser playback (optional)"""

GP_PREPARE_BROWSER_VIDEO = True  # Convert to H.264.

gp_playback_path = gp_prepare_browser_video(
    gp_video_run, prepare_browser_video=GP_PREPARE_BROWSER_VIDEO,
)

"""## 10. Last frame (optional)"""

GP_SHOW_LAST_FRAME = False
if GP_SHOW_LAST_FRAME and gp_video_run.get("last_prediction") is not None:
    gp_last_bgr = gp_render_video_frame(gp_video_run["last_prediction"], gp_video_run["last_visuals"])
    plt.figure(figsize=(16, 8))
    plt.imshow(cv2.cvtColor(gp_last_bgr, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    plt.show()
    plt.close()
    del gp_last_bgr

