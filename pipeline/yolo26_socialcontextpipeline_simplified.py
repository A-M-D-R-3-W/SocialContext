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
GP_DRAW_GROUND = False          # True = show floor segmentation.
GP_DRAW_BUBBLES = True
GP_DRAW_TOPDOWN = True
GP_TOPDOWN_X_LIMITS = (-10.0, 10.0)  # Relative units.
GP_TOPDOWN_Y_LIMITS = (-2.0, 20.0)
GP_TOPDOWN_PANEL_WIDTH = 420
GP_PREVIEW_GROUND = False
GP_STOP_ON_ERROR = True

GP_TRACK_LOST_SECONDS = 1.0
GP_TRACK_GMC_METHOD = "sparseOptFlow"  # "none" disables camera-motion compensation.
GP_GROUP_JOIN_SECONDS = 0.30
GP_GROUP_MIN_OBSERVATIONS = 3
GP_GROUP_HOLD_SECONDS = 0.75
GP_GROUP_ID_HOLD_SECONDS = 3.0  # Remember identity across gaps, without holding membership.
# RGB group colors: exclude red/orange; gray remains available for individuals.
GP_GROUP_COLORS = (
    (31, 119, 180), (44, 160, 44), (148, 103, 189), (23, 190, 207),
    (227, 119, 194), (188, 189, 34), (174, 199, 232), (152, 223, 138),
    (197, 176, 213), (158, 218, 229),
)
GP_DRAW_LOST_TRACKS = False
GP_UNPROJECTED_COLOR = (255, 165, 40)
GP_HELD_COLOR = (255, 225, 80)
GP_TOPDOWN_GROUND_TEXTURE = True
GP_TOPDOWN_SHOW_GRID = True

GP_STABILIZATION_ENABLED = True
GP_STABILIZE_GEOMETRY = True
GP_SMOOTH_INTRINSICS = True
GP_SMOOTH_PLANE = True
GP_SMOOTH_SCALE = True
GP_SMOOTH_ANCHORS = True
GP_SMOOTH_BOXES = True
GP_SMOOTH_KEYPOINTS = True
GP_SMOOTH_HEADINGS = True
GP_SMOOTH_HEIGHT = True
GP_FILTER_RESET_SECONDS = 0.50   # Reset after this gap.
GP_K_MIN_CUTOFF = 0.50
GP_K_JUMP_RATIO = 1.35
GP_NORMAL_MIN_CUTOFF = 2.0
GP_NORMAL_BETA = 2.0
GP_NORMAL_RESET_DEG = 12.0
GP_STAB_MIN_PLANE_SUPPORT = 0.35 # Minimum floor support.
GP_SCALE_MIN_CUTOFF = 0.75
GP_SCALE_BETA = 0.50
GP_ANCHOR_MIN_CUTOFF = 2.0
GP_ANCHOR_BETA = 8.0
GP_BOX_MIN_CUTOFF = 2.0
GP_BOX_BETA = 8.0
GP_JOINT_MIN_CUTOFF = 2.0
GP_JOINT_BETA = 8.0
GP_HEADING_MIN_CUTOFF = 1.5
GP_HEADING_BETA = 0.25
GP_HEIGHT_MIN_CUTOFF = 1.0
GP_HEIGHT_BETA = 0.25
GP_STAB_GRID_MULTIPLIER = 2.0
GP_STAB_GRID_COLOR = (155, 155, 90)
GP_OUTPUT_MAX_WIDTH = None

"""## 2. Ground segmentation

### 2.1 Load model
"""

import matplotlib.pyplot as plt
import numpy as np
import torch
from ultralytics import YOLO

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

model = YOLO("yolo26s-sem-ade20k.pt")

ground_classes = {
    "floor",
    "rug",
    "road",
    "sidewalk",
    "path",
    "grass",
    "earth",
}

floor_ids = [
    class_id
    for class_id, name in model.names.items()
    if name.lower() in ground_classes
]

if not floor_ids:
    raise ValueError("No matching ground classes found.")

"""### 2.2 Check video"""

import math

import cv2


def gp_probe_video(path, fps_override=None):
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Video not found: {path}. Edit GP_VIDEO_PATH above.")
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise RuntimeError(f"OpenCV could not open {path}; check the codec/file.")
        reported_fps = float(capture.get(cv2.CAP_PROP_FPS))
        fps = reported_fps if fps_override is None else float(fps_override)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Invalid FPS; set GP_FPS_OVERRIDE to the recording FPS.")
        count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, first = capture.read()
        if not ok or first is None:
            raise RuntimeError("The video opened but its first frame could not be decoded.")
        height, width = first.shape[:2]
        return {"path": str(path), "fps": fps,
                "reported_fps": reported_fps,
                "frame_count_reported": int(count) if math.isfinite(count) and count > 0 else None,
                "width": width, "height": height}
    finally:
        capture.release()

gp_video_info = gp_probe_video(GP_VIDEO_PATH, GP_FPS_OVERRIDE)

"""### 2.3 Ground masks"""

occluder_ids = [
    class_id
    for class_id, name in model.names.items()
    if name.lower() in {"person", "bicycle"}
]


def gp_ground_masks(bgr):
    height, width = bgr.shape[:2]
    result = model.predict(source=bgr, imgsz=640, device=gp_device, save=False, verbose=False)[0]
    labels = result.semantic_mask.data.cpu().numpy().squeeze()
    if labels.shape != (height, width):
        labels = cv2.resize(
            labels.astype(np.float32), (width, height), interpolation=cv2.INTER_NEAREST
        )

    visible = np.isin(labels, floor_ids)
    occluders = np.isin(labels, occluder_ids)
    if not visible.any() or not occluders.any():
        return visible, np.zeros_like(visible)

    interpolated = cv2.inpaint(
        visible.astype(np.uint8) * 255,
        occluders.astype(np.uint8) * 255,
        inpaintRadius=5,
        flags=cv2.INPAINT_NS,
    )
    return visible, occluders & (interpolated >= 128) & ~visible


def color_mask(image, mask, color, alpha=0.4):
    output = image.copy()
    output[mask] = ((1 - alpha) * image[mask] + alpha * np.array(color)).astype(np.uint8)
    return output

"""### 2.4 Preview (optional)"""

if GP_PREVIEW_GROUND:
    preview_capture = cv2.VideoCapture(gp_video_info["path"])
    try:
        preview_ok, preview_bgr = preview_capture.read()
    finally:
        preview_capture.release()
    if not preview_ok:
        raise RuntimeError("Could not decode preview frame.")

    visible, inferred = gp_ground_masks(preview_bgr)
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

import atexit
import hashlib
import importlib.metadata
import json
import subprocess
import sys
from contextlib import redirect_stdout, suppress
from io import StringIO
from itertools import combinations
from types import SimpleNamespace

from scipy.optimize import linear_sum_assignment

"""### 3.3 DA3 source"""

GP_DA3_COMMIT = "3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
gp_da3_root = GP_CACHE_ROOT / ("da3_source_" + GP_DA3_COMMIT[:10])
if not (gp_da3_root / "src/depth_anything_3/api.py").is_file():
    gp_da3_root.mkdir(parents=True, exist_ok=True)
    subprocess.check_call(["git", "init", "-q", str(gp_da3_root)])
    subprocess.check_call([
        "git", "-C", str(gp_da3_root), "fetch", "-q", "--depth", "1",
        "https://github.com/ByteDance-Seed/Depth-Anything-3.git",
        GP_DA3_COMMIT,
    ])
    subprocess.check_call([
        "git", "-C", str(gp_da3_root),
        "checkout", "-q", "--detach", "FETCH_HEAD",
    ])

gp_source_path = str(gp_da3_root / "src")
if gp_source_path not in sys.path:
    sys.path.insert(0, gp_source_path)

from depth_anything_3.api import DepthAnything3


class GPLocalDepthAnything3(DepthAnything3):
    """Use FP32 on CPU; preserve the pinned DA3 GPU precision policy."""

    @torch.inference_mode()
    def forward(
        self,
        image: torch.Tensor,
        extrinsics: torch.Tensor | None = None,
        intrinsics: torch.Tensor | None = None,
        export_feat_layers: list[int] | None = None,
        infer_gs: bool = False,
        use_ray_pose: bool = False,
        ref_view_strategy: str = "saddle_balanced",
    ) -> dict[str, torch.Tensor]:
        # The upstream forward method queries CUDA even when its input is on CPU.
        if image.device.type == "cpu":
            return self.model(
                image, extrinsics, intrinsics, export_feat_layers,
                infer_gs, use_ray_pose, ref_view_strategy,
            )
        return super().forward(
            image, extrinsics, intrinsics, export_feat_layers,
            infer_gs, use_ray_pose, ref_view_strategy,
        )


"""### 3.4 Model settings"""

GP_GRID_SPACING = 1.0
GP_PLANE_TOLERANCE = 0.10
GP_MAX_RANGE = 40.0
GP_MAX_IMAGE_SIDE = 1024
GP_DA3_WEIGHTS = "depth-anything/DA3-SMALL"
GP_DA3_PROCESS_RES = 504
GP_DA3_FLOOR_MEDIAN_Z = 5.0

GP_POSE_WEIGHTS = "yolo26s-pose.pt"
GP_PERSON_CONF = 0.35
GP_ANKLE_CONF = 0.50
GP_KEYPOINT_CONF = 0.30
GP_SHOW_SKELETON = False # True = show skeleton
GP_REQUIRE_BOTH_ANKLES = False
GP_PERSON_ANCHOR = "bbox"  # "bbox" or "ankles".

GP_BODY_ENABLED = True
GP_BODY_IMGSZ = 1024
GP_BODY_CONF = 0.35  # Detection score, not angle confidence.
GP_BODY_NMS_IOU = 0.50
GP_BODY_MAX_DETECTIONS = 300
GP_BODY_MATCH_IOU = 0.40
GP_BODY_MATCH_MARGIN = 0.05
GP_BODY_HALF = gp_device.type == "cuda"
GP_BODY_ARROW_HEIGHT_FRACTION = 0.45
GP_BODY_ARROW_COLOR = (255, 230, 0)
GP_BODY_CONE_WIDTH_DEG = 0.0  # Display only.
GP_BODY_YAW_OFFSET_DEG = 0.0
GP_BODY_TIMEOUT_SECONDS = 180.0
GP_BODY_REPO_COMMIT = '362f999e22bd50a4e73aca882b58c13f8a96a13c'
GP_BODY_HF_REVISION = '8ed0d81'
GP_BODY_WEIGHTS_FILENAME = 'coco_s_1024_e500_t010_w005_best.pt'
GP_BODY_WEIGHTS_SHA256 = 'bc6d63ee0f685a888e5ff94a84d8244ce23a817223010e100459137bacae3e27'
GP_BODY_CACHE = GP_CACHE_ROOT / "jointbdoe"

GP_PERSONAL_SPACE_K = 0.9
GP_HEIGHT_MIN_BOX_PX = 40
GP_HEIGHT_MIN_SAMPLES = 1
GP_HEIGHT_MAD_LIMIT = 3.5
GP_REFERENCE_HEIGHT_FALLBACK = None  # Relative units.

GP_GROUP_ORIENTATION_FILTER = True
GP_GROUP_FACING_DEG = 60.0
GP_GROUP_SAME_DIRECTION_DEG = 40.0
GP_GROUP_BACK_TO_BACK_DEG = 120.0
GP_ORIENTATION_REJECTED_COLOR = (255, 0, 0)  # RGB red.
GP_ORIENTATION_UNKNOWN_COLOR = (185, 115, 240)

GP_INDIVIDUAL_COLOR = (170, 170, 170)

if GP_PERSON_ANCHOR not in {"bbox", "ankles"}:
    raise ValueError('GP_PERSON_ANCHOR must be "bbox" or "ankles".')
if not np.isfinite(GP_PERSONAL_SPACE_K) or GP_PERSONAL_SPACE_K <= 0:
    raise ValueError("GP_PERSONAL_SPACE_K must be positive.")

"""### 3.5 Load depth and pose models"""

if (
    "gp_da3_model" not in globals()
    or globals().get("gp_loaded_da3_weights") != GP_DA3_WEIGHTS
):
    gp_da3_model = GPLocalDepthAnything3.from_pretrained(GP_DA3_WEIGHTS).to(gp_device).eval()
    gp_loaded_da3_weights = GP_DA3_WEIGHTS
else:
    gp_da3_model = gp_da3_model.to(gp_device).eval()

if (
    "gp_pose_model" not in globals()
    or globals().get("gp_loaded_pose_weights") != GP_POSE_WEIGHTS
):
    gp_pose_model = YOLO(GP_POSE_WEIGHTS)
    gp_loaded_pose_weights = GP_POSE_WEIGHTS

"""### 3.6 Scene classifier"""

from torchvision import models as gp_scene_models, transforms as gp_scene_transforms
from PIL import Image

# Scene classifier: edit these to match your trained model.
GP_SCENE_MODEL_PATH = Path("models/resnet18_scene_classifier.pth")
GP_SCENE_MODEL_NAME = "resnet18"  # Torchvision architecture name; filename goes above.
GP_SCENE_RESIZE_SIZE = 256  # Resize shorter edge, preserving aspect ratio.
GP_SCENE_INPUT_SIZE = 224   # Center crop size, as in evaluation_transform.
GP_SCENE_MEAN = (0.485, 0.456, 0.406)
GP_SCENE_STD = (0.229, 0.224, 0.225)

# This checkpoint includes the trained weights and class labels in output order.
gp_scene_checkpoint = torch.load(GP_SCENE_MODEL_PATH, map_location="cpu", weights_only=True)
GP_SCENE_CLASSES = gp_scene_checkpoint["class_names"]

gp_scene_device = gp_device
gp_scene_model = gp_scene_models.get_model(
    GP_SCENE_MODEL_NAME, weights=None, num_classes=len(GP_SCENE_CLASSES)
)
gp_scene_model.load_state_dict(gp_scene_checkpoint["model_state_dict"])
gp_scene_model = gp_scene_model.to(gp_scene_device).eval()
del gp_scene_checkpoint

# Match SceneClassifier.ipynb's validation/test preprocessing (no random augmentation).
gp_scene_transform = gp_scene_transforms.Compose([
    gp_scene_transforms.Resize(GP_SCENE_RESIZE_SIZE),
    gp_scene_transforms.CenterCrop(GP_SCENE_INPUT_SIZE),
    gp_scene_transforms.ToTensor(),
    gp_scene_transforms.Normalize(GP_SCENE_MEAN, GP_SCENE_STD),
])

@torch.inference_mode()
def gp_classify_scene(frame_bgr):
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    inputs = gp_scene_transform(Image.fromarray(frame_rgb)).unsqueeze(0).to(gp_scene_device)
    logits = gp_scene_model(inputs)
    probabilities = torch.softmax(logits, dim=1)
    confidence, class_id = probabilities[0].max(dim=0)
    class_id = int(class_id.item())
    return {"class_id": class_id, "label": GP_SCENE_CLASSES[class_id],
            "confidence": float(confidence.item())}

"""## 4. Geometry and groups

### 4.1 Depth and ground plane
"""

def gp_predict_da3(rgb, ground_interior):
    h, w = rgb.shape[:2]
    with torch.inference_mode():
        prediction = gp_da3_model.inference(
            [rgb],
            process_res=GP_DA3_PROCESS_RES,
            process_res_method="upper_bound_resize",
            use_ray_pose=False,
            export_dir=None,
        )

    raw_depth = np.asarray(prediction.depth[0], dtype=np.float32)
    ph, pw = raw_depth.shape
    processed_K = np.asarray(prediction.intrinsics[0], dtype=np.float64)
    if processed_K.shape != (3, 3):
        raise ValueError("Invalid predicted intrinsics shape.")

    K = np.diag([w / pw, h / ph, 1.0]) @ processed_K
    raw_depth = cv2.resize(raw_depth, (w, h), interpolation=cv2.INTER_LINEAR)
    del prediction

    if not np.isfinite(K).all() or abs(np.linalg.det(K)) < 1e-8:
        raise ValueError("Invalid predicted camera intrinsics.")

    reference = ground_interior & np.isfinite(raw_depth) & (raw_depth > 0)
    if reference.sum() < 100:
        raise ValueError("Too few valid visible-ground pixels.")

    depth_scale = GP_DA3_FLOOR_MEDIAN_Z / float(np.median(raw_depth[reference]))
    return raw_depth * depth_scale, K, depth_scale


def gp_fit_plane(points):
    if len(points) < 100:
        raise ValueError("Too few valid visible-ground points.")

    rng = np.random.default_rng(7)
    sample = points[rng.choice(len(points), min(6000, len(points)), replace=False)]
    triples = sample[rng.integers(0, len(sample), size=(400, 3))]
    normals = np.cross(
        triples[:, 1] - triples[:, 0],
        triples[:, 2] - triples[:, 0],
    )
    lengths = np.linalg.norm(normals, axis=1)
    good = lengths > 1e-7
    if not good.any():
        raise ValueError("Ground points do not define a stable plane.")

    normals = normals[good] / lengths[good, None]
    offsets = -np.einsum("ij,ij->i", normals, triples[good, 0])
    distances = np.abs(sample @ normals.T + offsets)
    best = np.argmax((distances < GP_PLANE_TOLERANCE).sum(axis=0))
    keep = distances[:, best] < GP_PLANE_TOLERANCE

    for _ in range(3):
        if keep.sum() < 3:
            raise ValueError("Too few plane inliers.")
        center = sample[keep].mean(axis=0)
        _, _, vh = np.linalg.svd(sample[keep] - center, full_matrices=False)
        normal = vh[-1]
        offset = -normal @ center
        keep = np.abs(sample @ normal + offset) < GP_PLANE_TOLERANCE

    if offset > 0:
        normal, offset = -normal, -offset

    support = float(keep.mean())
    if support < 0.40:
        raise ValueError(f"Weak plane fit: {support:.0%} inliers.")
    return normal, float(offset), support


def gp_plane_axes(normal):
    right = np.array([1.0, 0.0, 0.0])
    right -= normal * (right @ normal)
    length = np.linalg.norm(right)
    if length < 1e-6:
        raise ValueError("Plane orientation is unsuitable for a floor view.")
    right /= length
    forward = np.cross(right, normal)
    if forward[2] < 0:
        forward = -forward
    return right, forward


def gp_intersect_plane(rays, normal, offset):
    denominator = rays @ normal
    distance = np.divide(
        -offset, denominator,
        out=np.full_like(denominator, np.nan, dtype=np.float64),
        where=np.abs(denominator) > 1e-6,
    )
    points = rays * distance[..., None]
    valid = (
        np.isfinite(points).all(axis=-1)
        & (distance > 0)
        & (points[..., 2] > 0.1)
        & (np.linalg.norm(points, axis=-1) < GP_MAX_RANGE)
    )
    return points, valid

"""### 4.2 Person detection and projection"""

def gp_detect_all_people(bgr, frame_index):
    result = gp_pose_model.predict(source=bgr, imgsz=960, conf=GP_PERSON_CONF, device=gp_device, verbose=False)[0]
    if result.boxes is None:
        return []
    boxes = result.boxes.xyxy.cpu().numpy()
    scores = result.boxes.conf.cpu().numpy()
    has_keypoints = (result.keypoints is not None and result.keypoints.conf is not None)
    xy = result.keypoints.xy.cpu().numpy() if has_keypoints else None
    conf = result.keypoints.conf.cpu().numpy() if has_keypoints else None
    detections = []
    for i, (box, score) in enumerate(zip(boxes, scores)):
        available = has_keypoints and i < len(xy) and xy.shape[1] >= 17
        detection_id = f"D{frame_index}_{i + 1}"
        detections.append({
            "detection_index": i, "detection_id": detection_id, "label": detection_id,
            "track_id": None, "tracking_status": "unassigned", "observed": True,
            "box_xyxy": box.copy(), "detection_confidence": float(score),
            "keypoints_available": bool(available),
            "keypoints_xy": xy[i].copy() if available else None,
            "keypoints_confidence": conf[i].copy() if available else None,
            "ankle_confidence": conf[i, [15, 16]].copy() if available else None,
            "projection_status": "unavailable", "projection_reason": "not_processed",
            "projection_reasons": [], "anchor_method": GP_PERSON_ANCHOR, "anchor_uv": None,
            "camera_xyz": None, "ground_xy": None, "height_relative": None,
            "bubble_radius_relative": None, "group_id": None, "group_status": "position_unknown",
            "color_rgb": GP_UNPROJECTED_COLOR,
        })
    return detections


def gp_project_detections(detections, image_hw, K=None, normal=None, offset=None, geometry_error=None):
    h, w = image_hw
    geometry_available = all(v is not None for v in (K, normal, offset))
    if geometry_available:
        inverse_K = np.linalg.inv(K)
        right, forward = gp_plane_axes(normal)
        origin = -offset * normal
    projected = []
    for person in detections:
        reasons = []
        box = np.asarray(person["box_xyxy"])
        if not np.isfinite(box).all() or box[2] <= box[0] or box[3] <= box[1]:
            reasons.append("invalid_bbox")
        if GP_PERSON_ANCHOR == "bbox" and np.isfinite(box).all() and box[3] >= h - 2:
            reasons.append("bbox_bottom_truncated")
        if not person["keypoints_available"]:
            reasons.append("keypoints_unavailable")
            valid_ankles = np.array([False, False])
        else:
            ankles = person["keypoints_xy"][[15, 16]]
            scores = person["ankle_confidence"]
            valid_ankles = ((scores >= GP_ANKLE_CONF) & np.isfinite(ankles).all(axis=1)
                            & (ankles[:, 0] > 0) & (ankles[:, 0] < w)
                            & (ankles[:, 1] > 0) & (ankles[:, 1] < h))
            if valid_ankles.sum() < (2 if GP_REQUIRE_BOTH_ANKLES else 1):
                reasons.append("insufficient_valid_ankles")
        if not geometry_available:
            reasons.append("geometry_unavailable")
            person["geometry_error"] = geometry_error
        if not reasons:
            x1, y1, x2, y2 = box
            anchor = (np.array([(x1 + x2) / 2, y2]) if GP_PERSON_ANCHOR == "bbox"
                      else ankles[valid_ankles].mean(axis=0))
            if not (np.isfinite(anchor).all() and 0 <= anchor[0] < w and 0 <= anchor[1] < h):
                reasons.append("invalid_anchor")
            else:
                person["anchor_uv"] = anchor.copy()
                ray = inverse_K @ np.array([*anchor, 1.0])
                point, valid = gp_intersect_plane(ray, normal, offset)
                if not bool(valid):
                    reasons.append("invalid_ground_intersection")
                else:
                    relative = point - origin
                    person.update(camera_xyz=point.copy(),
                                  ground_xy=np.array([relative @ right, relative @ forward]))
        person["projection_reasons"] = reasons
        person["projection_reason"] = reasons[0] if reasons else None
        person["projection_status"] = "unavailable" if reasons else "valid"
        if not reasons:
            projected.append(person)
    return projected

"""### 4.3 Heights and bubbles"""

def gp_person_height(person, K, normal, image_hw):
    h, w = image_hw
    x1, y1, x2, y2 = map(float, person["box_xyxy"])
    if (
        y2 - y1 < GP_HEIGHT_MIN_BOX_PX
        or x1 <= 2 or y1 <= 2
        or x2 >= w - 2 or y2 >= h - 2
    ):
        return np.nan

    up = -normal
    a = K @ person["camera_xyz"]
    b = K @ up
    denominator = b[1] - y1 * b[2]
    if abs(denominator) < 1e-8:
        return np.nan

    height = (y1 * a[2] - a[1]) / denominator
    if not np.isfinite(height) or height <= 0:
        return np.nan

    head = person["camera_xyz"] + height * up
    projected = K @ head
    if head[2] <= 0.1 or projected[2] <= 0:
        return np.nan

    head_uv = projected[:2] / projected[2]
    if not x1 <= head_uv[0] <= x2:
        return np.nan
    return float(height)


def gp_assign_bubbles(people, K, normal, image_hw):
    for person in people:
        person["height_relative"] = gp_person_height(
            person, K, normal, image_hw
        )
        person["height_reference_inlier"] = False
        person["bubble_radius_relative"] = None

    indices = [
        i for i, p in enumerate(people)
        if np.isfinite(p["height_relative"])
    ]
    heights = np.array([people[i]["height_relative"] for i in indices])
    keep = np.ones(len(heights), dtype=bool)

    if len(heights) >= 3:
        median = float(np.median(heights))
        mad = float(np.median(np.abs(heights - median)))
        tolerance = GP_HEIGHT_MAD_LIMIT * max(1.4826 * mad, 0.05 * median)
        keep = np.abs(heights - median) <= tolerance

    accepted = heights[keep]
    reference_height = None
    source = "unavailable"

    if len(accepted) >= GP_HEIGHT_MIN_SAMPLES:
        reference_height = float(np.median(accepted))
        source = "median reconstructed upright height"
        for index, flag in zip(indices, keep):
            people[index]["height_reference_inlier"] = bool(flag)
    elif GP_REFERENCE_HEIGHT_FALLBACK is not None:
        reference_height = float(GP_REFERENCE_HEIGHT_FALLBACK)
        if not np.isfinite(reference_height) or reference_height <= 0:
            raise ValueError("Reference-height fallback must be positive.")
        source = "manual scene-relative fallback"

    if reference_height is not None:
        radius = 0.5 * GP_PERSONAL_SPACE_K * reference_height
        for person in people:
            person["bubble_radius_relative"] = radius

    return reference_height, len(accepted), source

"""### 4.4 Proximity groups"""

def gp_assign_proximity_groups(people, reference_height):
    for person in people:
        person.update(
            group_id=None, group_size=None, group_status="unassigned", color_rgb=GP_INDIVIDUAL_COLOR
        )
    if people and reference_height is None:
        return [], [], [], False

    parents = list(range(len(people)))

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    proximity_pairs = []
    for i, j in combinations(range(len(people)), 2):
        first, second = people[i], people[j]
        distance = float(np.linalg.norm(first["ground_xy"] - second["ground_xy"]))
        threshold = first["bubble_radius_relative"] + second["bubble_radius_relative"]
        if distance <= threshold:
            parents[root(j)] = root(i)
            proximity_pairs.append({
                "people": (first["label"], second["label"]),
                "distance_relative": distance,
                "distance_in_reference_heights": distance / reference_height,
            })

    components = {}
    for index, person in enumerate(people):
        components.setdefault(root(index), []).append(person)
    candidates = []
    for members in components.values():
        if len(members) == 1:
            person = members[0]
            person.update(group_status="individual", group_size=1)
        else:
            candidates.append(members)

    candidates.sort(key=lambda members: (
        float(np.mean([person["ground_xy"][0] for person in members])),
        float(np.mean([person["ground_xy"][1] for person in members])),
    ))
    groups = [
        dict(gp_group_measurements(members), group_id=group_id, label=f"G{group_id}",
             color_rgb=gp_stable_group_color(group_id))
        for group_id, members in enumerate(candidates, start=1)
    ]
    individuals = [person["label"] for person in people if person["group_status"] == "individual"]
    return groups, proximity_pairs, individuals, True


def gp_group_measurements(people):
    boxes = np.asarray([person["box_xyxy"] for person in people])
    return {
        "count": len(people),
        "members": [person["label"] for person in people],
        "centroid_ground_xy": np.mean([person["ground_xy"] for person in people], axis=0),
        "box_xyxy": np.array([
            boxes[:, 0].min(), boxes[:, 1].min(), boxes[:, 2].max(), boxes[:, 3].max(),
        ]),
    }


def gp_stable_group_color(group_id):
    return GP_GROUP_COLORS[(group_id - 1) % len(GP_GROUP_COLORS)]

"""### 4.5 Body directions"""

def gp_group_heading(person):
    body = person.get('body_orientation', {})
    if body.get('status') != 'estimated':
        return None
    value = np.asarray(body.get('direction_ground_xy'), dtype=float)
    if value.shape != (2,) or not np.isfinite(value).all():
        return None
    length = float(np.linalg.norm(value))
    return value / length if length > 1e-8 else None


def gp_direction_angle(first, second):
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    length = float(np.linalg.norm(first) * np.linalg.norm(second))
    if not np.isfinite(length) or length <= 1e-10:
        return None
    return float(np.degrees(np.arccos(np.clip((first @ second) / length, -1, 1))))


def gp_group_orientation_pair(first, second, center):
    result = {
        'people': (first['label'], second['label']),
        'status': 'unknown', 'reason': 'missing body orientation', 'rules': [],
        'heading_difference_deg': None, 'toward_other_deg': [None, None],
        'toward_candidate_center_deg': [None, None], 'back_to_back': False,
    }
    a, b = gp_group_heading(first), gp_group_heading(second)
    if a is None or b is None:
        return result
    first_xy, second_xy = np.asarray(first['ground_xy']), np.asarray(second['ground_xy'])
    displacement = second_xy - first_xy
    delta = gp_direction_angle(a, b)
    toward = [gp_direction_angle(a, displacement), gp_direction_angle(b, -displacement)]
    toward_center = [gp_direction_angle(a, center - first_xy),
                     gp_direction_angle(b, center - second_xy)]
    result.update({'heading_difference_deg': delta, 'toward_other_deg': toward,
                   'toward_candidate_center_deg': toward_center})
    if delta is None:
        result['reason'] = 'invalid heading'
        return result
    back = all(v is not None and v > GP_GROUP_BACK_TO_BACK_DEG + 1e-7 for v in toward)
    result['back_to_back'] = bool(back)
    if back:
        result.update(status='rejected', reason='back_to_back')
        return result
    rules = []
    if all(v is not None and v <= GP_GROUP_FACING_DEG + 1e-7 for v in toward):
        rules.append('facing_each_other')
    if delta <= GP_GROUP_SAME_DIRECTION_DEG + 1e-7:
        rules.append('same_direction')
    if all(v is not None and v <= GP_GROUP_FACING_DEG + 1e-7 for v in toward_center):
        rules.append('shared_candidate_center')
    result.update(status='passed' if rules else 'rejected', rules=rules,
                   reason='+'.join(rules) if rules else 'no_orientation_rule_passed')
    return result

"""### 4.6 Group membership"""

def gp_assign_groups(people, reference_height):
    for person in people:
        person.update(candidate_group_id=None, candidate_group_size=None,
                      candidate_color_rgb=None, orientation_filter={
                          'decision': 'not_candidate', 'reason': 'no proximity candidate',
                          'compatible_people': [], 'unknown_people': [], 'rules': [],
                      })
    instantaneous_groups, proximity_pairs, individuals, available = gp_assign_proximity_groups(people, reference_height)
    if not available:
        for person in people:
            person['orientation_filter'].update(decision='unassigned', reason='proximity grouping unavailable')
        return [], proximity_pairs, individuals, False, [], [], [], []
    by_label = {p['label']: p for p in people}
    groups, candidates, all_checks, rejected, unknown = [], [], [], [], []
    lookup = {}
    for raw in instantaneous_groups:
        candidate_id = raw['group_id']
        members = [by_label[label] for label in raw['members']]
        center = raw['centroid_ground_xy']
        candidate = dict(raw)
        candidate.update(candidate_id=candidate_id, label=f'C{candidate_id}',
                         centroid_ground_xy=center.copy(), accepted_members=[],
                         rejected_members=[], unknown_members=[], accepted_group_id=None,
                         accepted_count=0, rejected_count=0, unknown_count=0)
        per_person = {p['label']: [] for p in members}
        for person in members:
            person.update(candidate_group_id=candidate_id, candidate_group_size=len(members),
                          candidate_color_rgb=raw['color_rgb'])
        for first, second in combinations(members, 2):
            check = gp_group_orientation_pair(first, second, center)
            check['candidate_group_id'] = candidate_id
            all_checks.append(check)
            lookup[frozenset(check['people'])] = check
            per_person[first['label']].append((second['label'], check))
            per_person[second['label']].append((first['label'], check))
        kept = []
        for person in members:
            checks = per_person[person['label']]
            compatible = [label for label, check in checks if check['status'] == 'passed']
            uncertain = [label for label, check in checks if check['status'] == 'unknown']
            rules = sorted({rule for _, check in checks if check['status'] == 'passed' for rule in check['rules']})
            if not GP_GROUP_ORIENTATION_FILTER or compatible:
                decision = 'kept'
                reason = 'orientation filter disabled' if not GP_GROUP_ORIENTATION_FILTER else 'compatible peer: ' + ', '.join(compatible)
                kept.append(person)
                candidate['accepted_members'].append(person['label'])
            elif uncertain:
                decision, reason = 'unknown', 'no passing pair; orientation unavailable for at least one comparison'
                person.update(group_id=None, group_size=None, group_status='orientation_unknown',
                              color_rgb=GP_ORIENTATION_UNKNOWN_COLOR)
                candidate['unknown_members'].append(person['label'])
                unknown.append(person['label'])
            else:
                decision = 'rejected'
                reason = ('back-to-back with all candidate peers' if checks and all(c['back_to_back'] for _, c in checks)
                          else 'no facing, shared-center or same-direction match')
                person.update(group_id=None, group_size=None, group_status='orientation_rejected',
                              color_rgb=GP_ORIENTATION_REJECTED_COLOR)
                candidate['rejected_members'].append(person['label'])
                rejected.append(person['label'])
            person['orientation_filter'] = {
                'decision': decision, 'reason': reason, 'compatible_people': compatible,
                'unknown_people': uncertain, 'rules': rules,
                'candidate_center_ground_xy': center.copy(),
            }

        if kept:
            group = dict(raw, candidate_group_id=candidate_id, **gp_group_measurements(kept))
            for person in kept:
                person.update(group_id=candidate_id, group_size=len(kept), group_status='grouped',
                              color_rgb=raw['color_rgb'])
            groups.append(group)
            candidate['accepted_group_id'] = candidate_id
        candidate.update(accepted_count=len(kept), rejected_count=len(candidate['rejected_members']),
                         unknown_count=len(candidate['unknown_members']))
        candidates.append(candidate)
    for pair in proximity_pairs:
        check = lookup.get(frozenset(pair['people']))
        pair['candidate_group_id'] = by_label[pair['people'][0]]['candidate_group_id']
        pair['orientation_status'] = check['status'] if check else 'unknown'
        pair['orientation_reason'] = check['reason'] if check else 'not evaluated'
        pair['orientation_rules'] = list(check['rules']) if check else []
    return groups, proximity_pairs, individuals, True, candidates, all_checks, rejected, unknown

"""## 5. Body orientation

### 5.1 Worker code
"""

GP_BODY_WORKER_SOURCE = r'''
import argparse
import json
import sys
import traceback
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', required=True)
    parser.add_argument('--weights', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--imgsz', type=int, default=1024)
    parser.add_argument('--half', action='store_true')
    args = parser.parse_args()
    protocol_out = sys.stdout
    sys.stdout = sys.stderr

    def send(value):
        protocol_out.write(json.dumps(value, allow_nan=False) + '\n')
        protocol_out.flush()

    try:
        sys.path.insert(0, str(Path(args.repo).resolve()))
        import cv2
        import numpy as np
        import torch
        import torch.nn as nn
        from models.common import Conv
        from utils.augmentations import letterbox
        from utils.general import non_max_suppression, scale_coords

        device = torch.device(args.device)
        if device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('JointBDOE requires the selected CUDA device.')
        torch.set_num_threads(2)

        checkpoint = torch.load(args.weights, map_location='cpu', weights_only=False)
        model = checkpoint.get('ema')
        if model is None:
            model = checkpoint['model']
        model = model.float().eval()
        for module in model.modules():
            if isinstance(module, nn.Upsample) and not hasattr(module, 'recompute_scale_factor'):
                module.recompute_scale_factor = None
            if isinstance(module, Conv):
                module._non_persistent_buffers_set = set()
        model = model.fuse().eval().to(device)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        half = bool(args.half and device.type == 'cuda')
        if half:
            model.half()
        stride = int(model.stride.max())
        imgsz = int(np.ceil(args.imgsz / stride) * stride)
        detection_head = model.model[-1]
        if int(getattr(detection_head, 'num_angles', 0)) != 1 or int(detection_head.no) != 7:
            raise RuntimeError('Expected the single-class, one-angle JointBDOE checkpoint.')
        warmed_shapes = set()
        send({'ready': True})
    except Exception:
        send({'error': traceback.format_exc()})
        return

    source = sys.stdin.buffer
    while True:
        line = source.readline()
        if not line:
            break
        try:
            request = json.loads(line)
            height, width = map(int, request['shape_hw'])
            byte_count = height * width * 3
            if height <= 0 or width <= 0 or byte_count > 200_000_000:
                raise ValueError('Invalid image size.')

            payload = source.read(byte_count)
            if len(payload) != byte_count:
                raise EOFError('Incomplete image payload.')
            bgr = np.frombuffer(payload, dtype=np.uint8).reshape(height, width, 3)
            padded = letterbox(bgr, new_shape=imgsz, auto=True, stride=stride)[0]
            array = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1))
            tensor = torch.from_numpy(array).to(device)
            tensor = tensor.half() if half else tensor.float()
            tensor = tensor.unsqueeze(0) / 255.0
            shape = tuple(tensor.shape)
            with torch.inference_mode():
                if shape not in warmed_shapes:
                    model(tensor, augment=False)
                    warmed_shapes.add(shape)
                prediction = model(tensor, augment=False)[0]
                output = non_max_suppression(
                    prediction, conf_thres=float(request['conf']),
                    iou_thres=float(request['nms_iou']),
                    max_det=int(request['max_det']), num_angles=1,
                )[0]
                detections = []
                if len(output):
                    output[:, :4] = scale_coords(tensor.shape[2:], output[:, :4].clone(), (height, width))
                    values = output.detach().float().cpu().numpy()
                    for row in values:
                        if not np.isfinite(row).all() or row[2] <= row[0] or row[3] <= row[1]:
                            continue
                        detections.append({
                            'box_xyxy': row[:4].tolist(),
                            'detection_confidence': float(row[4]),
                            'yaw_mebow_deg': float(row[6] * 360.0) % 360.0,
                        })
            send({'detections': detections})
        except Exception:
            send({'error': traceback.format_exc()})

if __name__ == '__main__':
    main()
'''

"""### 5.2 Worker setup"""

from queue import Empty, Queue
from threading import Thread


class GPBodyOrientationWorker:
    def __init__(self, repo, weights, script):
        self._closed = False
        self.responses = Queue()
        command = [
            sys.executable, "-u", str(script), "--repo", str(repo), "--weights", str(weights),
            "--imgsz", str(GP_BODY_IMGSZ),
            "--device", GP_DEVICE,
        ]
        if GP_BODY_HALF:
            command.append("--half")
        self.process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            cwd=repo, env={**os.environ, "MPLBACKEND": "Agg"},
        )
        self.reader = Thread(target=self._read_responses, daemon=True)
        self.reader.start()
        try:
            self._receive()
        except BaseException:
            self.close()
            raise
        atexit.register(self.close)

    def _read_responses(self) -> None:
        # A blocking reader thread works with subprocess pipes on Windows and Linux.
        try:
            for line in self.process.stdout:
                self.responses.put(line)
        finally:
            self.responses.put(b"")

    def _receive(self) -> dict:
        try:
            line = self.responses.get(timeout=GP_BODY_TIMEOUT_SECONDS)
        except Empty as error:
            raise RuntimeError("JointBDOE worker timed out.") from error
        if not line:
            raise RuntimeError("JointBDOE worker exited without a response.")
        response = json.loads(line)
        if "error" in response:
            raise RuntimeError(f"JointBDOE failed:\n{response['error']}")
        return response

    def predict(self, bgr):
        if self.process.poll() is not None:
            raise RuntimeError("JointBDOE worker has stopped. Restart the pipeline.")
        image = np.ascontiguousarray(bgr, dtype=np.uint8)
        request = {
            "shape_hw": list(image.shape[:2]),
            "conf": GP_BODY_CONF,
            "nms_iou": GP_BODY_NMS_IOU,
            "max_det": GP_BODY_MAX_DETECTIONS,
        }
        try:
            stdin = self.process.stdin
            stdin.write((json.dumps(request) + "\n").encode())
            stdin.write(image.tobytes())
            stdin.flush()
            return self._receive()["detections"]
        except BaseException:
            self.close()
            raise

    def close(self):
        if self._closed:
            return
        self._closed = True
        process = self.process
        with suppress(OSError):
            process.stdin.close()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        finally:
            self.reader.join(timeout=2)
            process.stdout.close()
            atexit.unregister(self.close)


def gp_setup_body_orientation():
    if not GP_BODY_ENABLED:
        return None

    from huggingface_hub import hf_hub_download

    if (GP_BODY_IMGSZ < 128 or not 0 <= GP_BODY_CONF <= 1
            or not 0 <= GP_BODY_NMS_IOU <= 1 or not 0 <= GP_BODY_MATCH_IOU <= 1
            or GP_BODY_MATCH_MARGIN < 0 or GP_BODY_MAX_DETECTIONS < 1
            or GP_BODY_ARROW_HEIGHT_FRACTION <= 0 or not 0 <= GP_BODY_CONE_WIDTH_DEG <= 180):
        raise ValueError("Invalid GP_BODY_* settings.")

    repo = GP_BODY_CACHE / ("source_" + GP_BODY_REPO_COMMIT[:10])
    if not (repo / "models/yolo.py").is_file():
        repo.mkdir(parents=True, exist_ok=True)
        subprocess.check_call(["git", "init", "-q", str(repo)])
        subprocess.check_call([
            "git", "-C", str(repo), "fetch", "-q", "--depth", "1",
            "https://github.com/hnuzhy/JointBDOE.git", GP_BODY_REPO_COMMIT,
        ])
        subprocess.check_call(["git", "-C", str(repo), "checkout", "-q", "--detach", "FETCH_HEAD"])
    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if commit != GP_BODY_REPO_COMMIT:
        raise RuntimeError("JointBDOE cache does not match the pinned source revision.")

    weights = Path(hf_hub_download(
        repo_id="HoyerChou/JointBDOE", filename=GP_BODY_WEIGHTS_FILENAME, revision=GP_BODY_HF_REVISION,
    ))
    with weights.open("rb") as source:
        checksum = hashlib.sha256()
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(chunk)
        digest = checksum.hexdigest()
    if digest != GP_BODY_WEIGHTS_SHA256:
        raise RuntimeError("JointBDOE checkpoint SHA256 mismatch; refusing to load it.")
    script = GP_BODY_CACHE / "gp_jointbdoe_worker.py"
    script.write_text(GP_BODY_WORKER_SOURCE, encoding="utf-8")
    return GPBodyOrientationWorker(repo, weights, script)

"""### 5.3 Match detections"""

def gp_box_iou_matrix(first, second):
    first = np.asarray(first, dtype=float).reshape(-1, 4)
    second = np.asarray(second, dtype=float).reshape(-1, 4)
    low = np.maximum(first[:, None, :2], second[None, :, :2])
    high = np.minimum(first[:, None, 2:], second[None, :, 2:])
    intersection = np.maximum(high - low, 0).prod(axis=-1)
    area_first = np.maximum(first[:, 2:] - first[:, :2], 0).prod(axis=-1)
    area_second = np.maximum(second[:, 2:] - second[:, :2], 0).prod(axis=-1)
    union = area_first[:, None] + area_second[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def gp_body_direction(yaw_mebow_deg, normal):
    angle = np.deg2rad((float(yaw_mebow_deg) + GP_BODY_YAW_OFFSET_DEG) % 360)
    ground_xy = np.array([-np.sin(angle), np.cos(angle)])
    right, forward = gp_plane_axes(normal)
    direction = ground_xy[0] * right + ground_xy[1] * forward
    return ground_xy, direction, float(np.degrees(np.arctan2(ground_xy[0], ground_xy[1])) % 360)


def gp_assign_body_orientation(people, detections, normal, reference_height):
    for person in people:
        person['body_orientation'] = {
            'status': 'unmatched' if GP_BODY_ENABLED else 'disabled',
            'reason': 'no reliable JointBDOE box match',
            'yaw_mebow_deg': None, 'yaw_ground_deg': None,
            'direction_ground_xy': None, 'direction_camera_xyz': None,
            'detection_confidence': None, 'match_iou': None,
            'angular_confidence': None,
            'arrow_length_relative': None,
        }
    if not GP_BODY_ENABLED or not people or not detections:
        return 0
    usable = [d for d in detections
              if np.isfinite(d['yaw_mebow_deg'])
              and np.isfinite(d['detection_confidence'])
              and float(d['detection_confidence']) >= GP_BODY_CONF
              and np.isfinite(d['box_xyxy']).all()]
    if not usable:
        return 0
    iou = gp_box_iou_matrix([p['box_xyxy'] for p in people], [d['box_xyxy'] for d in usable])

    reward = np.where(iou >= GP_BODY_MATCH_IOU, iou, 0.0)
    rows, columns = linear_sum_assignment(reward, maximize=True)
    matched = 0
    for row, col in zip(rows, columns):
        overlap = float(iou[row, col])
        if overlap < GP_BODY_MATCH_IOU:
            continue
        other_row = np.delete(iou[row], col)
        other_column = np.delete(iou[:, col], row)
        if ((len(other_row) and other_row.max() >= overlap - GP_BODY_MATCH_MARGIN)
                or (len(other_column) and other_column.max() >= overlap - GP_BODY_MATCH_MARGIN)):
            people[row]['body_orientation'].update({
                'status': 'ambiguous_match', 'reason': 'similar overlapping person boxes',
            })
            continue
        person, detection = people[row], usable[col]
        direction_xy, direction_xyz, ground_yaw = gp_body_direction(detection['yaw_mebow_deg'], normal)
        individual_height = person.get('height_relative')
        drawing_height = individual_height
        if drawing_height is None or not np.isfinite(drawing_height) or drawing_height <= 0:
            drawing_height = reference_height

        if drawing_height is None or not np.isfinite(drawing_height) or drawing_height <= 0:
            drawing_height = abs(float(person['camera_xyz'] @ normal))
        length = GP_BODY_ARROW_HEIGHT_FRACTION * float(drawing_height)
        person['body_orientation'].update({
            'status': 'estimated', 'reason': 'pretrained JointBDOE-S; one-to-one box match',
            'yaw_mebow_deg': float(detection['yaw_mebow_deg']),
            'yaw_ground_deg': ground_yaw,
            'direction_ground_xy': direction_xy.copy(),
            'direction_camera_xyz': direction_xyz.copy(),
            'detection_confidence': float(detection['detection_confidence']),
            'match_iou': overlap, 'box_xyxy': np.asarray(detection['box_xyxy']).copy(),
            'arrow_length_relative': length,
            'angle_convention': 'MEBOW: 0 away, 90 left, 180 toward, 270 right',
        })
        matched += 1
    return matched

"""## 6. Drawing

### 6.1 Direction arrows
"""

def gp_body_geometry(person, normal):
    body = person.get('body_orientation', {})
    if body.get('status') != 'estimated':
        return None, None
    foot = person['camera_xyz']
    length = body['arrow_length_relative']
    segment = np.vstack([foot, foot + length * body['direction_camera_xyz']])
    cone = None
    if GP_BODY_CONE_WIDTH_DEG > 0:
        right, forward = gp_plane_axes(normal)
        angles = np.deg2rad(np.linspace(
            body['yaw_ground_deg'] - GP_BODY_CONE_WIDTH_DEG / 2,
            body['yaw_ground_deg'] + GP_BODY_CONE_WIDTH_DEG / 2, 31,
        ))
        arc = foot + length * (np.sin(angles)[:, None] * right + np.cos(angles)[:, None] * forward)
        cone = np.vstack([foot, arc, foot])
    return segment, cone


def gp_draw_body_image(image, person, K, normal):
    segment, cone = gp_body_geometry(person, normal)
    if segment is None:
        return
    color = GP_BODY_ARROW_COLOR
    h, w = image.shape[:2]

    def project(points):
        if np.any(points[:, 2] <= 0.1):
            return None
        homogeneous = points @ K.T
        uv = homogeneous[:, :2] / homogeneous[:, 2:]
        if not np.isfinite(uv).all() or np.max(np.abs(uv)) > 1e6:
            return None
        return np.rint(uv).astype(np.int32)

    if cone is not None:
        polygon = project(cone)
        if polygon is not None:
            overlay = image.copy()
            cv2.fillPoly(overlay, [polygon], color)
            cv2.addWeighted(overlay, 0.18, image, 0.82, 0, dst=image)
            cv2.polylines(image, [polygon], True, color, 1, cv2.LINE_AA)
    endpoints = project(segment)
    if endpoints is not None:
        visible, first, second = cv2.clipLine((0, 0, w, h), tuple(endpoints[0]), tuple(endpoints[1]))
        if visible:
            cv2.arrowedLine(image, first, second, (0, 0, 0), 5, cv2.LINE_AA, tipLength=0.25)
            cv2.arrowedLine(image, first, second, color, 3, cv2.LINE_AA, tipLength=0.25)

"""### 6.2 Bubbles and skeletons"""

def gp_draw_bubble_image(image, person, K, normal):
    radius = person["bubble_radius_relative"]
    if radius is None:
        return

    right, forward = gp_plane_axes(normal)
    theta = np.linspace(0, 2 * np.pi, 181)
    ring = (
        person["camera_xyz"]
        + radius * np.cos(theta)[:, None] * right
        + radius * np.sin(theta)[:, None] * forward
    )
    projected = ring @ K.T
    good = np.isfinite(projected).all(axis=1) & (ring[:, 2] > 0.1)
    uv = np.full((len(ring), 2), np.nan)
    uv[good] = projected[good, :2] / projected[good, 2, None]
    h, w = image.shape[:2]

    for i in range(len(ring) - 1):
        if not (good[i] and good[i + 1]):
            continue
        segment = uv[i:i + 2]
        if np.max(np.abs(segment)) > 1e7:
            continue
        p1, p2 = np.rint(segment).astype(int)
        visible, p1, p2 = cv2.clipLine(
            (0, 0, w, h), tuple(p1), tuple(p2)
        )
        if visible:
            cv2.line(image, p1, p2, person["color_rgb"], 2, cv2.LINE_AA)


def gp_draw_skeleton(image, person, color):
    if not GP_SHOW_SKELETON:
        return
    xy = person["keypoints_xy"]
    confidence = person["keypoints_confidence"]
    h, w = image.shape[:2]
    valid = (
        (confidence >= GP_KEYPOINT_CONF)
        & np.isfinite(xy).all(axis=1)
        & (xy[:, 0] > 0) & (xy[:, 0] < w)
        & (xy[:, 1] > 0) & (xy[:, 1] < h)
    )
    bones = [
        (0, 1), (0, 2), (1, 2), (1, 3), (2, 4),
        (3, 5), (4, 6), (5, 6),
        (5, 7), (7, 9), (6, 8), (8, 10),
        (5, 11), (6, 12), (11, 12),
        (11, 13), (13, 15), (12, 14), (14, 16),
    ]
    for a, b in bones:
        if valid[a] and valid[b]:
            cv2.line(
                image, tuple(np.rint(xy[a]).astype(int)),
                tuple(np.rint(xy[b]).astype(int)),
                color, 2, cv2.LINE_AA,
            )
    for joint in xy[valid]:
        center = tuple(np.rint(joint).astype(int))
        cv2.circle(image, center, 4, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(image, center, 2, color, -1, cv2.LINE_AA)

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
    gp_body_worker = gp_setup_body_orientation()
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

class GPTrackerDetections:
    def __init__(self, boxes, scores):
        self.xyxy = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        self.conf = np.asarray(scores, dtype=np.float32).reshape(-1)
        self.cls = np.zeros(len(self.conf), dtype=np.float32)

    @property
    def xywh(self):
        boxes = self.xyxy.copy()
        boxes[:, :2] = (self.xyxy[:, :2] + self.xyxy[:, 2:]) / 2
        boxes[:, 2:] = self.xyxy[:, 2:] - self.xyxy[:, :2]
        return boxes

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, index):
        return GPTrackerDetections(self.xyxy[index], self.conf[index])


class GPVideoTracker:
    def __init__(self, processed_fps):
        import ultralytics
        if ultralytics.__version__ != "8.4.215":
            raise RuntimeError("This pipeline expects ultralytics==8.4.215. Run setup.ps1, then restart the pipeline.")
        from ultralytics.trackers.bot_sort import BOTSORT
        from ultralytics.utils import YAML
        from ultralytics.trackers.basetrack import TrackState
        self.TrackState = TrackState
        cfg = YAML.load(Path(ultralytics.__file__).parent / "cfg/trackers/botsort.yaml")
        cfg.update(track_buffer=max(1, int(np.ceil(processed_fps * GP_TRACK_LOST_SECONDS))),
                   gmc_method=GP_TRACK_GMC_METHOD, with_reid=False,
                   track_high_thresh=min(0.25, GP_PERSON_CONF),
                   track_low_thresh=min(0.10, GP_PERSON_CONF),
                   new_track_thresh=min(0.25, GP_PERSON_CONF))
        self.tracker = BOTSORT(SimpleNamespace(**cfg))
        self.last_seen = {}

    def update(self, detections, bgr, timestamp):
        valid_indices = [i for i, p in enumerate(detections)
                         if np.isfinite(p["box_xyxy"]).all() and np.isfinite(p["detection_confidence"])
                         and p["box_xyxy"][2] > p["box_xyxy"][0] and p["box_xyxy"][3] > p["box_xyxy"][1]]
        data = GPTrackerDetections([detections[i]["box_xyxy"] for i in valid_indices],
                                   [detections[i]["detection_confidence"] for i in valid_indices])
        self.tracker.update(data, bgr)
        assigned = set()
        for track in self.tracker.tracked_stracks:
            if track.state != self.TrackState.Tracked or track.frame_id != self.tracker.frame_id:
                continue
            index = int(track.idx)
            if not 0 <= index < len(valid_indices):
                continue
            index = valid_indices[index]
            if index in assigned:
                continue
            assigned.add(index)
            tid = int(track.track_id)
            detections[index].update(track_id=tid, label=f"T{tid}",
                                     tracking_status="confirmed" if track.is_activated else "tentative")
            self.last_seen[tid] = float(timestamp)

        lost = []
        live = {p["track_id"] for p in detections if p["track_id"] is not None}
        for track in self.tracker.lost_stracks:
            tid = int(track.track_id)
            age = timestamp - self.last_seen.get(tid, -float("inf"))
            if track.state != self.TrackState.Lost or not 0 <= age <= GP_TRACK_LOST_SECONDS:
                continue
            live.add(tid)
            lost.append({"track_id": tid, "label": f"T{tid}", "observed": False,
                         "tracking_status": "predicted", "box_xyxy": np.asarray(track.xyxy).copy(),
                         "last_observed_age_s": float(age), "projection_status": "unavailable",
                         "projection_reason": "no_current_detection", "ground_xy": None,
                         "camera_xyz": None, "temporal_group_id": None})
        self.last_seen = {tid: value for tid, value in self.last_seen.items() if tid in live}
        return lost, live


class GPGroupMemory:
    def __init__(self):
        self.pairs = {}
        self.previous_groups = {}
        self.group_last_seen = {}
        self.next_group_id = 1
        self.last_timestamp = None

    def update(self, detections, instantaneous_groups, lost, live_ids, timestamp):
        if self.last_timestamp is not None and timestamp <= self.last_timestamp:
            raise ValueError("Tracking requires strictly increasing source timestamps; reset state for a new run.")
        self.last_timestamp = float(timestamp)
        current = {p["track_id"]: p for p in detections if p.get("track_id") is not None}
        reliable = {tid: p for tid, p in current.items() if p["tracking_status"] == "confirmed"}
        label_to_id = {p["label"]: tid for tid, p in reliable.items()}
        positives = set()
        for group in instantaneous_groups:
            ids = sorted(label_to_id[label] for label in group["members"] if label in label_to_id)
            positives.update(combinations(ids, 2))
        for pair in set(self.pairs) | positives:
            a, b = pair
            entry = self.pairs.get(pair)
            if entry is not None and timestamp - entry["last_positive"] > GP_GROUP_HOLD_SECONDS + 1e-9:
                self.pairs.pop(pair, None)
                entry = None
            if a not in live_ids or b not in live_ids:
                self.pairs.pop(pair, None)
                continue
            pa, pb = reliable.get(a), reliable.get(b)
            evidence = "unknown"
            if pair in positives:
                evidence = "positive"
            elif pa is not None and pb is not None:
                observable = all(p["projection_status"] == "valid" and
                                 p.get("group_status") not in {"unassigned", "orientation_unknown", "position_unknown"}
                                 for p in (pa, pb))
                if observable:
                    evidence = "negative"
            if evidence == "positive":
                if entry is None:
                    entry = {"first_positive": timestamp, "positive_hits": 0,
                             "last_positive": timestamp, "active": False, "last_evidence": None}
                    self.pairs[pair] = entry
                if entry["last_evidence"] != "positive" and not entry["active"]:
                    entry.update(first_positive=timestamp, positive_hits=0)
                entry["positive_hits"] += 1
                entry["last_positive"] = timestamp
                if (entry["positive_hits"] >= GP_GROUP_MIN_OBSERVATIONS and
                        timestamp - entry["first_positive"] >= GP_GROUP_JOIN_SECONDS - 1e-9):
                    entry["active"] = True
            elif entry is not None and not entry["active"]:
                self.pairs.pop(pair, None)
                continue
            if entry is not None:
                entry["last_evidence"] = evidence
        edges = {pair: value for pair, value in self.pairs.items() if value["active"]}
        adjacency = {}
        for a, b in edges:
            adjacency.setdefault(a, set()).add(b)
            adjacency.setdefault(b, set()).add(a)
        components = []
        visited = set()
        for start in sorted(adjacency):
            if start in visited:
                continue
            stack, component = [start], set()
            while stack:
                node = stack.pop()
                if node in component:
                    continue
                component.add(node)
                stack.extend(adjacency[node] - component)
            visited |= component
            components.append(component)
        # Identity memory is separate from the existing pair/membership hold.
        # Briefly missing groups are remembered but are not emitted as active groups.
        previous_ids = sorted(gid for gid in self.previous_groups
                              if timestamp - self.group_last_seen[gid]
                              <= GP_GROUP_ID_HOLD_SECONDS + 1e-9)
        assignments = {}
        if components and previous_ids:
            shared = np.array([[len(members & self.previous_groups[gid])
                                for gid in previous_ids] for members in components])
            jaccard = np.array([[len(members & self.previous_groups[gid]) /
                                 len(members | self.previous_groups[gid]) for gid in previous_ids]
                                for members in components])
            # A continuing core of two tracks keeps the ID when others join/leave.
            # Prefer more shared members, then Jaccard similarity; forbid zero/one-track matches.
            score = np.where(shared >= 2, shared + jaccard, 0.0)
            rows, cols = linear_sum_assignment(-score)
            for row, col in zip(rows, cols):
                if score[row, col] > 0:
                    assignments[int(row)] = previous_ids[col]
        groups = []
        next_previous = {gid: self.previous_groups[gid] for gid in previous_ids}
        next_seen = {gid: self.group_last_seen[gid] for gid in previous_ids}
        for index, members in enumerate(components):
            gid = assignments.get(index)
            if gid is None:
                gid = self.next_group_id
                self.next_group_id += 1
            next_previous[gid] = members
            next_seen[gid] = float(timestamp)
            member_edges = [entry for pair, entry in edges.items() if set(pair) <= members]
            observed = all(tid in reliable and reliable[tid]["projection_status"] == "valid" for tid in members)
            observed &= all(entry["last_evidence"] == "positive" for entry in member_edges)
            status = "observed" if observed else "held"
            visible = [current[tid] for tid in sorted(members) if tid in current]
            projected = [p for p in visible if p["projection_status"] == "valid"]
            boxes = np.array([p["box_xyxy"] for p in visible]) if visible else None
            box = (np.array([boxes[:, 0].min(), boxes[:, 1].min(), boxes[:, 2].max(), boxes[:, 3].max()])
                   if boxes is not None else None)
            groups.append({"group_id": gid, "label": f"G{gid}", "status": status,
                           "count": len(members), "member_track_ids": sorted(members),
                           "members": [f"T{tid}" for tid in sorted(members)],
                           "observed_member_count": len(visible), "projected_member_count": len(projected),
                           "box_xyxy": box, "color_rgb": gp_stable_group_color(gid),
                           "centroid_ground_xy": np.mean([p["ground_xy"] for p in projected], axis=0)
                           if len(projected) == len(members) else None,
                           "evidence_age_s": max(timestamp - entry["last_positive"] for entry in member_edges)})
        self.previous_groups = next_previous
        self.group_last_seen = next_seen
        membership = {tid: group for group in groups for tid in group["member_track_ids"]}
        pending = {tid for pair, entry in self.pairs.items() if not entry["active"] for tid in pair}
        uncertain_ids = {tid for pair, entry in edges.items() if entry["last_evidence"] != "positive" for tid in pair}
        for person in detections + lost:
            tid = person.get("track_id")
            group = membership.get(tid)
            person["temporal_group_id"] = None if group is None else group["group_id"]
            if group is not None:
                person.update(membership_status=group["status"], group_evidence_age_s=group["evidence_age_s"],
                              temporal_color_rgb=group["color_rgb"])
            elif tid in pending:
                person["membership_status"] = "pending"
            elif (not person.get("observed", False) or person.get("projection_status") != "valid"
                  or person.get("tracking_status") != "confirmed" or tid in uncertain_ids
                  or person.get("group_status") in {"unassigned", "orientation_unknown"}):
                person["membership_status"] = "unknown"
            else:
                person["membership_status"] = "no_current_group"
        return groups

class GPOneEuro:
    def __init__(self, minimum_cutoff, beta=0.):
        if minimum_cutoff <= 0 or beta < 0:
            raise ValueError("Filter cutoffs must be positive and beta nonnegative.")
        self.minimum_cutoff = float(minimum_cutoff)
        self.beta = float(beta)
        self.reset_seconds = GP_FILTER_RESET_SECONDS
        self.timestamp = self.raw = self.value = self.velocity = None

    @staticmethod
    def alpha(cutoff, dt):
        return 1. / (1. + 1. / (2. * np.pi * cutoff * dt))

    def reset(self, sample, timestamp):
        sample = np.asarray(sample, dtype=np.float64)
        if not np.isfinite(sample).all() or not np.isfinite(timestamp):
            raise ValueError("Filter sample and time must be finite.")
        self.timestamp = float(timestamp)
        self.raw = self.value = sample.copy()
        self.velocity = np.zeros_like(sample)
        return sample.copy()

    def update(self, sample, timestamp):
        sample = np.asarray(sample, dtype=np.float64)
        if not np.isfinite(sample).all() or not np.isfinite(timestamp):
            raise ValueError("Filter sample and time must be finite.")
        if self.timestamp is None:
            return self.reset(sample, timestamp)
        dt = float(timestamp) - self.timestamp
        if dt <= 0:
            raise ValueError("Filter timestamps must increase.")
        if dt > self.reset_seconds or sample.shape != self.value.shape:
            return self.reset(sample, timestamp)
        derivative = (sample - self.raw) / dt
        a = self.alpha(1.0, dt)
        velocity = a * derivative + (1 - a) * self.velocity
        cutoff = self.minimum_cutoff + self.beta * float(np.linalg.norm(velocity))
        a = self.alpha(cutoff, dt)
        self.value = a * sample + (1 - a) * self.value
        self.raw, self.velocity, self.timestamp = sample.copy(), velocity, float(timestamp)
        return self.value.copy()


class GPStabilizer:
    def __init__(self):
        self.intrinsics = GPOneEuro(GP_K_MIN_CUTOFF, 0.)
        self.normal = GPOneEuro(GP_NORMAL_MIN_CUTOFF, GP_NORMAL_BETA)
        self.height = GPOneEuro(GP_SCALE_MIN_CUTOFF, GP_SCALE_BETA)
        self.reference_height = GPOneEuro(GP_HEIGHT_MIN_CUTOFF, GP_HEIGHT_BETA)
        self.track_filters = {}

    def filter_track(self, tid, name, sample, timestamp, minimum_cutoff, beta):
        if tid is None:
            return np.asarray(sample).copy()
        key = (int(tid), name)
        if key not in self.track_filters:
            self.track_filters[key] = GPOneEuro(minimum_cutoff, beta)
        return self.track_filters[key].update(sample, timestamp)

    def prune(self, live_ids):
        self.track_filters = {k: v for k, v in self.track_filters.items() if k[0] in live_ids}

    def geometry(self, raw, current_floor_points, image_hw, timestamp):
        K = np.asarray(raw["intrinsics"], dtype=np.float64)
        normal = np.asarray(raw["normal"], dtype=np.float64)
        offset = float(raw["offset"])
        if not GP_STABILIZATION_ENABLED or not GP_STABILIZE_GEOMETRY:
            return dict(raw), {"mode": "disabled", "scale_correction": 1., "normal_fallback": False}
        h, w = image_hw
        if K[0, 0] <= 0 or K[1, 1] <= 0 or offset >= -1e-8:
            raise ValueError("Invalid intrinsics or ground-plane distance for stabilization.")

        parameters = np.array([np.log(K[0, 0] / w), np.log(K[1, 1] / h), K[0, 2] / w, K[1, 2] / h])
        intrinsic_reset = False
        if GP_SMOOTH_INTRINSICS:
            if self.intrinsics.raw is not None:
                intrinsic_reset = np.max(np.abs(parameters[:2] - self.intrinsics.raw[:2])) > np.log(GP_K_JUMP_RATIO)
            filtered = (self.intrinsics.reset(parameters, timestamp) if intrinsic_reset
                        else self.intrinsics.update(parameters, timestamp))
        else:
            filtered = parameters
        stabilized_K = K.copy()
        stabilized_K[0, 0], stabilized_K[1, 1] = np.exp(filtered[0]) * w, np.exp(filtered[1]) * h
        stabilized_K[0, 2], stabilized_K[1, 2] = filtered[2] * w, filtered[3] * h

        A = np.linalg.solve(stabilized_K, K)
        transformed_normal = np.linalg.solve(A.T, normal)
        length = np.linalg.norm(transformed_normal)
        transformed_normal /= length
        transformed_offset = offset / length
        measured_height = abs(transformed_offset)
        height = (float(np.exp(self.height.update(np.array(np.log(measured_height)), timestamp)))
                  if GP_SMOOTH_SCALE else measured_height)
        scale = height / measured_height
        normal_reset = False
        if GP_SMOOTH_PLANE:
            if self.normal.value is not None:
                prior = self.normal.value / max(np.linalg.norm(self.normal.value), 1e-12)
                angle = np.degrees(np.arccos(np.clip(prior @ transformed_normal, -1., 1.)))
                normal_reset = angle > GP_NORMAL_RESET_DEG
            filtered_normal = (self.normal.reset(transformed_normal, timestamp) if normal_reset or intrinsic_reset
                               else self.normal.update(transformed_normal, timestamp))
            filtered_normal /= max(np.linalg.norm(filtered_normal), 1e-12)
        else:
            filtered_normal = transformed_normal.copy()
        stable_offset = -height

        sample = np.asarray(current_floor_points)[::max(1, len(current_floor_points) // 4000)][:4000]
        transformed = (sample @ A.T) * scale
        tolerance = GP_PLANE_TOLERANCE * scale * max(np.linalg.norm(A, 2), 1.)
        residual_support = float(np.mean(np.abs(transformed @ filtered_normal + stable_offset) < tolerance))
        fallback = residual_support < GP_STAB_MIN_PLANE_SUPPORT
        if fallback:
            filtered_normal = transformed_normal.copy()
            self.normal.reset(filtered_normal, timestamp)
            residual_support = float(np.mean(np.abs(transformed @ filtered_normal + stable_offset) < tolerance))
        right, forward = gp_plane_axes(filtered_normal)
        result = dict(raw)
        result.update(intrinsics=stabilized_K, normal=filtered_normal, offset=stable_offset,
                      ground_origin_camera_xyz=-stable_offset * filtered_normal,
                      ground_right=right, ground_forward=forward,
                      depth_scale=raw.get("depth_scale", 1.) * scale,
                      normalization="raw DA3 floor-median units followed by causal relative plane-distance smoothing; not metric")
        diagnostics = {"mode": "filtered", "scale_correction": float(scale),
                       "normal_fallback": bool(fallback), "normal_reset": bool(normal_reset),
                       "intrinsics_reset": bool(intrinsic_reset), "current_floor_support": residual_support,
                       "measured_camera_plane_distance": measured_height,
                       "filtered_camera_plane_distance": height,
                       "note": "causal relative-scale smoothing; slow scale drift and actual camera motion remain"}
        return result, diagnostics

    def measurements(self, detections, geometry, image_hw, timestamp):
        if not GP_STABILIZATION_ENABLED:
            return
        h, w = image_hw
        wh = np.array([w, h], dtype=float)
        if geometry is not None:
            K, normal, offset = geometry["intrinsics"], geometry["normal"], geometry["offset"]
            inverse_K = np.linalg.inv(K)
            right, forward = gp_plane_axes(normal)
            origin = -offset * normal
        for person in detections:
            tid = person.get("track_id")
            person["measurement_anchor_uv"] = person["anchor_uv"].copy() if person["anchor_uv"] is not None else None
            person["measurement_box_xyxy"] = person["box_xyxy"].copy()
            if GP_SMOOTH_ANCHORS and geometry is not None and person["projection_status"] == "valid":
                anchor = self.filter_track(tid, "anchor", person["anchor_uv"] / wh, timestamp,
                                           GP_ANCHOR_MIN_CUTOFF, GP_ANCHOR_BETA) * wh
                point, valid = gp_intersect_plane(inverse_K @ np.array([*anchor, 1.]), normal, offset)
                if bool(valid) and 0 <= anchor[0] < w and 0 <= anchor[1] < h:
                    person.update(anchor_uv=anchor, camera_xyz=point,
                                  ground_xy=np.array([(point - origin) @ right, (point - origin) @ forward]),
                                  anchor_filter_status="filtered")
                else:
                    person["anchor_filter_status"] = "current_measurement_fallback"
                    if tid is not None:
                        self.track_filters[(tid, "anchor")].reset(person["measurement_anchor_uv"] / wh, timestamp)
            if GP_SMOOTH_BOXES and np.isfinite(person["box_xyxy"]).all():
                divisor = np.array([w, h, w, h], dtype=float)
                box = self.filter_track(tid, "box", person["box_xyxy"] / divisor, timestamp,
                                        GP_BOX_MIN_CUTOFF, GP_BOX_BETA) * divisor
                if box[2] > box[0] and box[3] > box[1]:
                    person["box_xyxy"] = box
            if GP_SMOOTH_KEYPOINTS and person.get("keypoints_available"):
                xy, confidence = person["keypoints_xy"].copy(), person["keypoints_confidence"]
                for joint, value in enumerate(xy):
                    if confidence[joint] >= GP_KEYPOINT_CONF and np.isfinite(value).all() and 0 < value[0] < w and 0 < value[1] < h:
                        xy[joint] = self.filter_track(tid, f"joint_{joint}", value / wh, timestamp,
                                                     GP_JOINT_MIN_CUTOFF, GP_JOINT_BETA) * wh
                person["keypoints_xy"] = xy

    def heights(self, projected, reference_height, geometry, timestamp):
        if not GP_STABILIZATION_ENABLED or not GP_SMOOTH_HEIGHT:
            return reference_height
        plane_distance = abs(float(geometry["offset"]))
        for person in projected:
            height = person.get("height_relative")
            if height is not None and np.isfinite(height) and height > 0:
                person["measurement_height_relative"] = float(height)
                log_ratio = np.log(height / plane_distance)
                filtered = self.filter_track(person.get("track_id"), "height", np.array(log_ratio), timestamp,
                                             GP_HEIGHT_MIN_CUTOFF, GP_HEIGHT_BETA)
                person["height_relative"] = float(np.exp(filtered) * plane_distance)

        if reference_height is None:
            return None
        ratio = float(np.exp(self.reference_height.update(np.array(np.log(reference_height / plane_distance)), timestamp)))
        filtered_reference = ratio * plane_distance
        for person in projected:
            person["bubble_radius_relative"] = .5 * GP_PERSONAL_SPACE_K * filtered_reference
        return float(filtered_reference)

    def headings(self, projected, geometry, timestamp):
        if not GP_STABILIZATION_ENABLED or not GP_SMOOTH_HEADINGS:
            return
        for person in projected:
            body = person.get("body_orientation", {})
            if body.get("status") != "estimated":
                continue
            yaw = float(body["yaw_mebow_deg"])
            radians = np.deg2rad(yaw)
            vector = np.array([np.cos(radians), np.sin(radians)])
            filtered = self.filter_track(person.get("track_id"), "heading", vector, timestamp,
                                         GP_HEADING_MIN_CUTOFF, GP_HEADING_BETA)
            length = np.linalg.norm(filtered)
            smoothed = float(np.degrees(np.arctan2(filtered[1], filtered[0])) % 360.) if length > 1e-6 else yaw
            xy, xyz, ground_yaw = gp_body_direction(smoothed, geometry["normal"])
            body.update(measurement_yaw_mebow_deg=yaw, yaw_mebow_deg=smoothed,
                        yaw_ground_deg=ground_yaw, direction_ground_xy=xy, direction_camera_xyz=xyz,
                        temporal_filter="circular_unit_vector")


def gp_new_video_state(processed_fps):
    return {"tracker": GPVideoTracker(processed_fps), "group_memory": GPGroupMemory(),
            "stabilizer": GPStabilizer(), "partial_prediction": None}

from collections import Counter


def gp_resize_video_frame(frame):
    h, w = frame.shape[:2]
    factor = min(1., GP_MAX_IMAGE_SIDE / max(h, w))
    size = (max(2, int(round(w * factor)) // 2 * 2), max(2, int(round(h * factor)) // 2 * 2))
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA) if size != (w, h) else frame.copy()


def gp_empty_view(frame_index, timestamp, image_hw):
    height, width = image_hw
    return {
        "schema_version": 4, "frame_index": frame_index, "timestamp_s": timestamp,
        "timestamp_basis": "frame_index / effective_input_fps", "view": "stabilized",
        "status": "ok", "reason": "", "units": "scene_relative", "identity_scope": "video_run",
        "image_size_wh": [width, height], "people": [], "projected_people": [], "lost_tracks": [],
        "instantaneous_groups": [], "groups": [], "grouping_available": False,
        "detected_people_count": 0, "projected_people_count": 0, "unprojected_people_count": 0,
        "group_count": 0, "instantaneous_group_count": None, "held_group_count": 0,
    }


def gp_finish_stabilized_view(view, geometry, body_detections, image_hw, state, live_ids, geometry_error):
    timestamp = view["timestamp_s"]
    detections, lost = view["people"], view["lost_tracks"]
    stabilizer = state["stabilizer"]
    if geometry is None:
        view.update(status="skipped", reason=geometry_error or "geometry unavailable")
        projected = gp_project_detections(detections, image_hw, geometry_error=view["reason"])
        stabilizer.measurements(detections, None, image_hw, timestamp)
        instantaneous_groups = []
    else:
        view.update(geometry)
        K, normal, offset = geometry["intrinsics"], geometry["normal"], geometry["offset"]
        projected = gp_project_detections(detections, image_hw, K, normal, offset)

        stabilizer.measurements(detections, geometry, image_hw, timestamp)
        reference_height, height_count, height_source = gp_assign_bubbles(projected, K, normal, image_hw)
        measured_reference = reference_height
        reference_height = stabilizer.heights(projected, reference_height, geometry, timestamp)
        matched = gp_assign_body_orientation(projected, body_detections, normal, reference_height)
        stabilizer.headings(projected, geometry, timestamp)
        (instantaneous_groups, pairs, individuals, available, candidates, orientation_pairs,
         rejected, unknown) = gp_assign_groups(projected, reference_height)
        available = bool(available and (not detections or projected))
        view.update(reference_height_relative=reference_height, measurement_reference_height_relative=measured_reference,
                    reference_height_sample_count=height_count, reference_height_source=height_source,
                    personal_space_k=GP_PERSONAL_SPACE_K, instantaneous_groups=instantaneous_groups,
                    instantaneous_group_count=len(instantaneous_groups) if available else None, grouping_available=available,
                    proximity_pairs=pairs, candidate_groups=candidates, orientation_pairs=orientation_pairs,
                    orientation_rejected=rejected, orientation_unknown=unknown, individuals=individuals,
                    body_orientation_matched_count=matched)
    for person in projected:
        person["instantaneous_group_id"] = person.get("group_id")
    memory = state["group_memory"]
    groups = memory.update(detections, instantaneous_groups, lost, live_ids, timestamp)
    view.update(projected_people=projected, projected_people_count=len(projected),
                unprojected_people_count=len(detections) - len(projected),
                projection_failure_counts=dict(Counter(p["projection_reason"] for p in detections
                                                      if p["projection_status"] != "valid")),
                groups=groups, group_count=len(groups), held_group_count=sum(g["status"] == "held" for g in groups),
                confirmed_track_count=sum(p["tracking_status"] == "confirmed" for p in detections),
                tentative_track_count=sum(p["tracking_status"] == "tentative" for p in detections))


def gp_process_frame(bgr, timestamp_s, frame_index, state):
    image_hw = bgr.shape[:2]
    height, width = image_hw
    result = gp_empty_view(frame_index, timestamp_s, image_hw)
    state["partial_prediction"] = result
    detections = gp_detect_all_people(bgr, frame_index)
    lost, live_ids = state["tracker"].update(detections, bgr, timestamp_s)
    result.update(
        people=detections, lost_tracks=lost, detected_people_count=len(detections),
        unprojected_people_count=len(detections),
    )
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    visuals = {"rgb": rgb}
    geometry = stabilized_geometry = None
    geometry_error = None

    # Geometry can fail on a usable video frame. Keep tracking and group memory running.
    stage = "segmentation_ground"
    try:
        visible, inferred = gp_ground_masks(bgr)
        visuals.update(visible=visible, inferred=inferred)
        interior = cv2.erode(visible.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)

        stage = "depth"
        with redirect_stdout(StringIO()):
            depth, intrinsics, depth_scale = gp_predict_da3(rgb, interior)

        stage = "plane_geometry"
        rows, cols = np.indices((height, width))
        rays = np.stack([cols, rows, np.ones_like(cols)], axis=-1) @ np.linalg.inv(intrinsics).T
        points = rays * depth[..., None]
        valid = (np.isfinite(points).all(axis=-1) & (points[..., 2] > 0.2)
                 & (np.linalg.norm(points, axis=-1) < GP_MAX_RANGE))
        floor_points = points[interior & valid]
        del points, rays, depth, rows, cols

        normal, offset, support = gp_fit_plane(floor_points)
        right, forward = gp_plane_axes(normal)
        geometry = {
            "normal": normal, "offset": offset, "intrinsics": intrinsics,
            "ground_origin_camera_xyz": -offset * normal, "ground_right": right, "ground_forward": forward,
            "sample_inlier_fraction": support, "depth_scale": depth_scale,
            "normalization": f"median interior visible-floor Z = {GP_DA3_FLOOR_MEDIAN_Z} relative units",
        }
    except ValueError as error:
        geometry_error = f"{stage}: {error}"
    else:
        try:
            stabilized_geometry, result["stabilization_geometry"] = state["stabilizer"].geometry(
                geometry, floor_points, image_hw, timestamp_s
            )
        except ValueError as error:
            geometry_error = str(error)
            result["stabilization_geometry"] = {"mode": "unavailable", "reason": geometry_error}
        del floor_points

    body_detections = gp_body_worker.predict(bgr) if GP_BODY_ENABLED and geometry is not None else []
    gp_finish_stabilized_view(result, stabilized_geometry, body_detections, image_hw, state, live_ids, geometry_error)
    state["stabilizer"].prune(live_ids)
    return result, visuals

"""### 7.3 Draw frames"""

def gp_video_text(image, text, xy, color=(255, 255, 255), scale=0.48):
    x, y = map(int, xy)
    if y < 8 or y >= image.shape[0]:
        return
    x = max(0, min(x, image.shape[1] - 20))
    available = max(10, image.shape[1] - x - 6)
    width = cv2.getTextSize(str(text), cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0]
    scale = max(0.24, min(scale, scale * available / max(1, width)))
    cv2.putText(image, str(text), (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, str(text), (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, tuple(map(int, color)), 1, cv2.LINE_AA)


def gp_dashed_box(image, box, color, thickness=2):
    if box is None or not np.isfinite(box).all():
        return
    h, w = image.shape[:2]
    x1, y1, x2, y2 = np.rint(box).astype(int)
    x1, x2 = int(np.clip(x1, 0, w - 1)), int(np.clip(x2, 0, w - 1))
    y1, y2 = int(np.clip(y1, 0, h - 1)), int(np.clip(y2, 0, h - 1))
    for a, b in (((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)),
                 ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))):
        length = max(abs(b[0] - a[0]), abs(b[1] - a[1]))
        if length <= 0:
            continue
        for start in range(0, length, 14):
            p = np.rint(np.array(a) + (np.array(b) - a) * start / length).astype(int)
            q = np.rint(np.array(a) + (np.array(b) - a) * min(start + 8, length) / length).astype(int)
            cv2.line(image, tuple(p), tuple(q), color, thickness, cv2.LINE_AA)


def gp_temporal_label(person):
    gid = person.get("temporal_group_id")
    if gid is None:
        return ""
    return f'G{gid}' + (" held" if person.get("membership_status") == "held" else "")


def gp_person_display_color(person):
    if person.get("projection_status") != "valid":
        return GP_UNPROJECTED_COLOR
    # Show current orientation rejection even while temporal membership is held.
    if person.get("group_status") == "orientation_rejected":
        return GP_ORIENTATION_REJECTED_COLOR
    if person.get("temporal_group_id") is not None:
        return gp_stable_group_color(person["temporal_group_id"])
    if person.get("group_status") == "orientation_unknown":
        return GP_ORIENTATION_UNKNOWN_COLOR
    # Pending/nonmembers should not inherit frame-local candidate group colors.
    return GP_INDIVIDUAL_COLOR


def gp_topdown_stabilized_view(prediction, visuals, height):
    width = max(180, int(GP_TOPDOWN_PANEL_WIDTH) // 2 * 2)
    panel = np.full((height, width, 3), 30, dtype=np.uint8)
    xmin, xmax = map(float, GP_TOPDOWN_X_LIMITS)
    ymin, ymax = map(float, GP_TOPDOWN_Y_LIMITS)
    margin, top, bottom = 18, 18, max(22, height - 18)
    scale = min((width - 2 * margin) / (xmax - xmin), max(1, bottom - top) / (ymax - ymin))
    left = (width - (xmax - xmin) * scale) / 2

    def pixel(xy):
        return tuple(np.rint([left + (xy[0] - xmin) * scale, top + (ymax - xy[1]) * scale]).astype(int))

    def inside(xy):
        return np.isfinite(xy).all() and xmin <= xy[0] <= xmax and ymin <= xy[1] <= ymax

    geometry_available = all(k in prediction for k in ("intrinsics", "normal", "offset")) and "visible" in visuals
    if geometry_available and GP_TOPDOWN_GROUND_TEXTURE:
        x0 = max(0, int(np.ceil(left)))
        x1 = min(width, int(np.floor(left + (xmax - xmin) * scale)) + 1)
        y0 = top
        y1 = min(height - 18, int(np.floor(top + (ymax - ymin) * scale)) + 1)
        if x1 > x0 and y1 > y0:
            x = xmin + (np.arange(x0, x1) - left) / scale
            y = ymax - (np.arange(y0, y1) - top) / scale
            xx, yy = np.meshgrid(x, y)
            normal, offset, K = prediction["normal"], prediction["offset"], prediction["intrinsics"]
            right, forward = gp_plane_axes(normal)
            points = -offset * normal + xx[..., None] * right + yy[..., None] * forward
            projected = points @ K.T
            z = projected[..., 2]
            mx = np.divide(projected[..., 0], z, out=np.full_like(z, -1.), where=z > 0.1)
            my = np.divide(projected[..., 1], z, out=np.full_like(z, -1.), where=z > 0.1)
            h, w = visuals["rgb"].shape[:2]
            valid = ((z > 0.1) & np.isfinite(mx) & np.isfinite(my) & (mx >= 0) & (my >= 0)
                     & (mx < w - 1) & (my < h - 1) & (np.linalg.norm(points, axis=-1) < GP_MAX_RANGE))
            mx = np.where(valid, mx, -1).astype(np.float32)
            my = np.where(valid, my, -1).astype(np.float32)

            def warp(array, method):
                return cv2.remap(array, mx, my, method, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

            texture = warp(visuals["rgb"], cv2.INTER_LINEAR)
            visible = warp(visuals["visible"].astype(np.uint8), cv2.INTER_NEAREST).astype(bool) & valid
            inferred = warp(visuals["inferred"].astype(np.uint8), cv2.INTER_NEAREST).astype(bool) & valid & ~visible
            roi = panel[y0:y1, x0:x1]
            roi[visible] = texture[visible]
            roi[inferred] = (255, 165, 0)
            if GP_TOPDOWN_SHOW_GRID:
                step, thickness = GP_GRID_SPACING * GP_STAB_GRID_MULTIPLIER, 0.8 / scale
                near_x = np.abs((xx + step / 2) % step - step / 2) < thickness
                near_y = np.abs((yy + step / 2) % step - step / 2) < thickness
                roi[(near_x | near_y) & (visible | inferred)] = GP_STAB_GRID_COLOR
    cv2.rectangle(panel, pixel((xmin, ymax)), pixel((xmax, ymin)), (100, 100, 100), 1)
    if inside((0, 0)):
        cv2.drawMarker(panel, pixel((0, 0)), (255, 70, 70), cv2.MARKER_CROSS, 13, 2)
    for i, person in enumerate(prediction.get("projected_people", [])):
        xy = np.asarray(person["ground_xy"])
        if not inside(xy):
            continue
        color = gp_person_display_color(person)
        center = pixel(xy)
        radius = person.get("bubble_radius_relative")
        if GP_DRAW_BUBBLES and radius is not None and np.isfinite(radius):
            cv2.circle(panel, center, min(10000, max(1, int(radius * scale))), color, 2, cv2.LINE_AA)
        cv2.circle(panel, center, 4, color, -1, cv2.LINE_AA)
        body = person.get("body_orientation", {})
        if body.get("status") == "estimated":
            endpoint = xy + np.asarray(body["direction_ground_xy"]) * body["arrow_length_relative"]
            if inside(endpoint):
                cv2.arrowedLine(panel, center, pixel(endpoint), GP_BODY_ARROW_COLOR, 2, tipLength=0.3)

        label_key = int(person.get("track_id") or person.get("detection_index", i))
        side = 1 if label_key % 2 == 0 else -1
        tx = center[0] + 9 if side == 1 else max(4, center[0] - 70)
        ty = int(np.clip(center[1] - 10 - (label_key % 3) * 12, top + 12, height - 22))
        cv2.line(panel, center, (tx, ty), color, 1, cv2.LINE_AA)
        gid = person.get("temporal_group_id")
        gp_video_text(panel, person["label"] + (f" G{gid}" if gid is not None else ""), (tx, ty), color, .40)
    if not geometry_available:
        gp_video_text(panel, "Map unavailable", (10, max(30, height // 2)), GP_UNPROJECTED_COLOR)
    return panel


def gp_render_stabilized_view(prediction, visuals):
    rgb = visuals["rgb"].copy()
    if GP_DRAW_GROUND and "visible" in visuals:
        rgb = color_mask(rgb, visuals["visible"], [0, 255, 120], alpha=.15)
        rgb = color_mask(rgb, visuals["inferred"], [255, 165, 0], alpha=.3)
    for person in prediction.get("people", []):
        box = person["box_xyxy"]
        if box is None or not np.isfinite(box).all():
            continue
        valid = person.get("projection_status") == "valid"
        color = gp_person_display_color(person)
        x1, y1, x2, y2 = np.rint(box).astype(int)
        if valid:
            cv2.rectangle(rgb, (x1, y1), (x2, y2), color, 2)
            if GP_DRAW_BUBBLES:
                gp_draw_bubble_image(rgb, dict(person, color_rgb=color), prediction["intrinsics"], prediction["normal"])
            gp_draw_body_image(rgb, person, prediction["intrinsics"], prediction["normal"])
        else:
            gp_dashed_box(rgb, box, color)
        if person.get("keypoints_available"):
            gp_draw_skeleton(rgb, person, color)
        group_label = gp_temporal_label(person)
        label = person["label"] + (" " + group_label if group_label else "")
        gp_video_text(rgb, label, (max(0, x1), max(44, y1 - 8)), color)
    if GP_DRAW_LOST_TRACKS:
        for person in prediction.get("lost_tracks", []):
            box = person["box_xyxy"]
            if not np.isfinite(box).all():
                continue
            gp_dashed_box(rgb, box, GP_HELD_COLOR, 1)
            gp_video_text(rgb, person["label"] + " predicted",
                          (int(max(0, box[0])), int(max(44, box[1] - 4))), GP_HELD_COLOR, .40)

    for group in prediction.get("groups", []):
        box = group["box_xyxy"]
        if box is None:
            continue
        color = tuple(group["color_rgb"])
        if group["status"] == "held":
            gp_dashed_box(rgb, box, color, 1)
        x1, y1, x2, y2 = np.rint(box).astype(int)
        label = f'{group["label"]}: {group["observed_member_count"]}/{group["count"]}'
        if group["status"] == "held":
            label += " held"
        gp_video_text(rgb, label, (max(0, x1), min(rgb.shape[0] - 8, y2 + 16)), color, .42)
    cv2.rectangle(rgb, (0, 0), (rgb.shape[1] - 1, 28), (20, 20, 20), -1)
    header = (f'Frame {prediction["frame_index"]} | {prediction["timestamp_s"]:.2f}s | '
              f'People {prediction.get("detected_people_count", 0)} | Groups {prediction.get("group_count", 0)}')
    if prediction["status"] != "ok":
        header += " | Error" if prediction["status"] == "error" else " | Geometry unavailable"
    gp_video_text(rgb, header, (6, 19), scale=.46)
    scene = prediction.get("scene")
    if scene is not None:
        gp_video_text(rgb, f'Scene: {scene["label"]} ({scene["confidence"]:.1%})',
                      (6, rgb.shape[0] - 12), scale=.60)
    if GP_DRAW_TOPDOWN:
        rgb = np.concatenate([rgb, gp_topdown_stabilized_view(prediction, visuals, rgb.shape[0])], axis=1)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def gp_render_video_frame(prediction, visuals):
    rendered = gp_render_stabilized_view(prediction, visuals)
    if GP_OUTPUT_MAX_WIDTH and rendered.shape[1] > GP_OUTPUT_MAX_WIDTH:
        scale = GP_OUTPUT_MAX_WIDTH / rendered.shape[1]
        size = (int(GP_OUTPUT_MAX_WIDTH) // 2 * 2,
                max(2, int(round(rendered.shape[0] * scale)) // 2 * 2))
        rendered = cv2.resize(rendered, size, interpolation=cv2.INTER_AREA)
    return rendered

"""### 7.4 Processing and exports"""

import csv
import platform
import uuid
from datetime import datetime, timezone
from itertools import count

GP_FRAME_FIELDS = [
    "frame_index", "timestamp_s", "status", "reason", "width", "height", "detected_people",
    "projected_people", "unprojected_people", "groups", "plane_inlier_fraction",
    "instantaneous_groups", "held_groups", "confirmed_tracks", "tentative_tracks", "lost_tracks",
    "projection_failure_counts", "normal_fallback", "normal_reset", "intrinsics_reset",
    "current_floor_support", "scale_correction",
]


def gp_json_safe(value):
    if isinstance(value, np.ndarray):
        return gp_json_safe(value.tolist())
    if isinstance(value, np.generic):
        return gp_json_safe(value.item())
    if isinstance(value, dict):
        return {str(key): gp_json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [gp_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def gp_frame_summary(prediction):
    width, height = prediction["image_size_wh"]
    geometry = prediction.get("stabilization_geometry", {})
    return {
        "frame_index": prediction["frame_index"], "timestamp_s": prediction["timestamp_s"],
        "status": prediction["status"], "reason": prediction["reason"],
        "width": width, "height": height,
        "detected_people": prediction.get("detected_people_count"),
        "projected_people": prediction.get("projected_people_count"),
        "unprojected_people": prediction.get("unprojected_people_count"),
        "groups": prediction.get("group_count"),
        "plane_inlier_fraction": prediction.get("sample_inlier_fraction"),
        "instantaneous_groups": prediction.get("instantaneous_group_count"),
        "held_groups": prediction.get("held_group_count"),
        "confirmed_tracks": prediction.get("confirmed_track_count"),
        "tentative_tracks": prediction.get("tentative_track_count"),
        "lost_tracks": len(prediction["lost_tracks"]),
        "projection_failure_counts": json.dumps(prediction.get("projection_failure_counts", {})),
        **{key: geometry.get(key) for key in
           ("normal_fallback", "normal_reset", "intrinsics_reset", "current_floor_support", "scale_correction")},
    }


def gp_validate_video_settings():
    for name, value in (("GP_FRAME_STRIDE", GP_FRAME_STRIDE), ("GP_MAX_FRAMES", GP_MAX_FRAMES)):
        if name == "GP_MAX_FRAMES" and value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if not math.isfinite(GP_START_SECONDS) or GP_START_SECONDS < 0:
        raise ValueError("GP_START_SECONDS must be finite and nonnegative.")
    if GP_END_SECONDS is not None and (not math.isfinite(GP_END_SECONDS) or GP_END_SECONDS <= GP_START_SECONDS):
        raise ValueError("GP_END_SECONDS must exceed GP_START_SECONDS.")
    for bounds in (GP_TOPDOWN_X_LIMITS, GP_TOPDOWN_Y_LIMITS):
        if len(bounds) != 2 or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
            raise ValueError("Top-down bounds must be finite (min, max) pairs.")
    if not (0 < GP_TRACK_LOST_SECONDS < math.inf
            and 0 <= GP_GROUP_HOLD_SECONDS <= GP_TRACK_LOST_SECONDS
            and 0 <= GP_GROUP_JOIN_SECONDS < math.inf
            and isinstance(GP_GROUP_MIN_OBSERVATIONS, int) and GP_GROUP_MIN_OBSERVATIONS >= 1
            and 0 < GP_GROUP_ID_HOLD_SECONDS < math.inf):
        raise ValueError("Invalid tracking or group-memory settings.")
    if not (GP_FILTER_RESET_SECONDS > 0 and GP_K_JUMP_RATIO > 1 and 0 < GP_NORMAL_RESET_DEG < 90
            and 0 < GP_STAB_MIN_PLANE_SUPPORT <= 1 and GP_STAB_GRID_MULTIPLIER > 0):
        raise ValueError("Invalid stabilization settings.")
    if not (0 <= GP_GROUP_FACING_DEG < GP_GROUP_BACK_TO_BACK_DEG <= 180
            and 0 <= GP_GROUP_SAME_DIRECTION_DEG <= 180):
        raise ValueError("Require 0 <= facing < back-to-back <= 180 and same-direction in [0, 180].")
    if GP_OUTPUT_MAX_WIDTH is not None and (not isinstance(GP_OUTPUT_MAX_WIDTH, int) or GP_OUTPUT_MAX_WIDTH < 320):
        raise ValueError("GP_OUTPUT_MAX_WIDTH must be None or an integer of at least 320.")


def gp_run_video():
    gp_validate_video_settings()
    info = gp_probe_video(GP_VIDEO_PATH, GP_FPS_OVERRIDE)
    fps = info["fps"]
    first_frame = math.ceil(GP_START_SECONDS * fps - 1e-9)
    end_frame = None if GP_END_SECONDS is None else math.ceil(GP_END_SECONDS * fps - 1e-9)
    output_fps = fps / GP_FRAME_STRIDE
    state = gp_new_video_state(output_fps)

    run_name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    output_dir = Path(GP_OUTPUT_ROOT).expanduser().resolve() / run_name
    output_dir.mkdir(parents=True)
    paths = {
        "video": output_dir / "stabilized.mp4", "predictions": output_dir / "predictions.jsonl",
        "metrics": output_dir / "frame_metrics.csv", "manifest": output_dir / "run_manifest.json",
    }
    packages = {}
    for package in ("ultralytics", "torch", "numpy", "opencv-python", "opencv-python-headless", "lap", "scipy"):
        with suppress(importlib.metadata.PackageNotFoundError):
            packages[package] = importlib.metadata.version(package)
    settings = {
        name: gp_json_safe(value) for name, value in globals().items()
        if name.startswith("GP_") and name not in {"GP_BODY_WORKER_SOURCE", "GP_FRAME_FIELDS"}
        and isinstance(value, (str, int, float, bool, tuple, list, dict, Path, type(None)))
    }
    manifest = {
        "schema_version": 4, "input": info, "settings": settings,
        "packages": packages, "python": platform.python_version(),
        "device": GP_DEVICE, "gpu": gp_gpu_name,
        "torch_cuda": torch.version.cuda,
        "output_fps": output_fps, "video_codec": "mp4v", "audio_included": False,
        "timestamp_basis": "source frame index / effective input fps; CFR assumption",
        "identity_scope": "video_run", "units": "scene_relative",
        "geometry": "DA3 predicted intrinsics and per-frame ground plane",
        "tracker": "BoT-SORT, image space, sparse optical flow GMC, no ReID; raw detections retained",
        "group_memory": "source-time pair hysteresis and one-to-one shared-track identity matching",
        "json_schema_note": "One stabilized result per frame. Instantaneous groups precede temporal membership. Measurement fields are filter inputs.",
        "video_layout": "stabilized camera overlay and stabilized top-down map",
        "scale_policy": "floor-median units followed by causal relative plane-distance filtering",
        "first_source_frame": first_frame, "source_end_frame_exclusive": end_frame,
        "frames_attempted": 0, "frames_written": 0,
        "status_counts": {"ok": 0, "skipped": 0, "error": 0},
        "completed": False, "stop_reason": "initializing",
    }
    paths["manifest"].write_text(json.dumps(gp_json_safe(manifest), indent=2, allow_nan=False), encoding="utf-8")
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
                if GP_MAX_FRAMES is not None and manifest["frames_attempted"] >= GP_MAX_FRAMES:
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
                if frame_index < first_frame or (frame_index - first_frame) % GP_FRAME_STRIDE:
                    continue

                timestamp = frame_index / fps
                bgr = gp_resize_video_frame(frame)
                scene = gp_classify_scene(frame)
                del frame
                state["partial_prediction"] = None
                pipeline_error = None
                try:
                    prediction, visuals = gp_process_frame(bgr, timestamp, frame_index, state)
                except Exception as error:
                    pipeline_error = error
                    prediction = state["partial_prediction"] or gp_empty_view(frame_index, timestamp, bgr.shape[:2])
                    prediction.update(status="error", reason=f"{type(error).__name__}: {error}")
                    visuals = {"rgb": cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)}

                prediction["scene"] = scene
                prediction["output_frame_index"] = None
                if GP_SAVE_VIDEO:
                    rendered = gp_render_video_frame(prediction, visuals)
                    height, width = rendered.shape[:2]
                    size = (width, height)
                    if writer is None:
                        writer = cv2.VideoWriter(str(paths["video"]), cv2.VideoWriter_fourcc(*"mp4v"), output_fps, size)
                        if not writer.isOpened():
                            raise RuntimeError("MP4 writer could not open. Check OpenCV codec support.")
                        manifest["output_size_wh"] = list(size)
                        output_size = size
                    elif size != output_size:
                        raise RuntimeError("Video frame dimensions changed; use a constant-size input video.")
                    writer.write(rendered)
                    del rendered
                    prediction["output_frame_index"] = manifest["frames_written"]
                    manifest["frames_written"] += 1

                predictions_file.write(json.dumps(gp_json_safe(prediction), allow_nan=False) + "\n")
                predictions_file.flush()
                summary_writer.writerow(gp_frame_summary(prediction))
                summary_file.flush()
                manifest["frames_attempted"] += 1
                manifest["status_counts"][prediction["status"]] += 1
                if manifest["frames_attempted"] == 1 or manifest["frames_attempted"] % 10 == 0:
                    print(f'Processed {manifest["frames_attempted"]} frames | {prediction["status"]}', flush=True)
                last_prediction, last_visuals = prediction, visuals
                if pipeline_error is not None and GP_STOP_ON_ERROR:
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
            completed=normal_exit and stop_reason not in {"early_decode_end", "no_frames_selected_or_decoded"},
            stop_reason=stop_reason, paths={name: str(path) for name, path in paths.items()},
        )
        paths["manifest"].write_text(json.dumps(gp_json_safe(manifest), indent=2, allow_nan=False), encoding="utf-8")
        # Keep partial outputs available after an interrupted or failed run.
        globals()["gp_video_run"] = {
            "output_dir": output_dir, "paths": paths, "manifest": manifest,
            "last_prediction": last_prediction, "last_visuals": last_visuals,
        }
    return gp_video_run

"""### 7.5 Run video

Pass `--max-frames 10` for a quick test.
"""

try:
    gp_video_run = gp_run_video()
finally:
    if gp_body_worker is not None:
        gp_body_worker.close()

"""## 8. Results

The run manifest records the inputs, settings, and completion status. Frame summaries and predictions contain the tracking and geometry results.
"""

import pandas as pd

frame_summary = pd.read_csv(gp_video_run["paths"]["metrics"])
if not frame_summary.empty:
    projection_failures = Counter()
    with gp_video_run["paths"]["predictions"].open(encoding="utf-8") as predictions_file:
        for line in predictions_file:
            for person in json.loads(line)["people"]:
                if person.get("projection_reason"):
                    projection_failures[person["projection_reason"]] += 1

    reasons = pd.DataFrame(
        projection_failures.most_common(), columns=["Primary projection failure", "Detection-frames"]
    )
    print(reasons.to_string(index=False))
    reasons.to_csv(gp_video_run["output_dir"] / "projection_failures.csv", index=False)
    print(frame_summary[[
        "frame_index", "detected_people", "projected_people", "instantaneous_groups",
        "groups", "held_groups", "normal_fallback",
    ]].head(20).to_string(index=False))

print(f'Outputs: {gp_video_run["output_dir"]}')
print(f'Status: {gp_video_run["manifest"]["stop_reason"]}')
for output in sorted(gp_video_run["output_dir"].iterdir()):
    if output.is_file():
        print(output)

"""## 9. Browser playback (optional)"""

import shutil

GP_PREPARE_BROWSER_VIDEO = True  # Convert to H.264.

gp_saved_video = gp_video_run["paths"]["video"]
gp_playback_path = gp_saved_video
if gp_saved_video.is_file() and gp_video_run["manifest"]["frames_written"]:
    gp_ffmpeg = shutil.which("ffmpeg")
    if GP_PREPARE_BROWSER_VIDEO and gp_ffmpeg:
        gp_browser_video = gp_saved_video.with_name("stabilized_browser.mp4")
        gp_conversion = subprocess.run([
            gp_ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(gp_saved_video), "-an", "-c:v", "libx264", "-preset", "fast",
            "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(gp_browser_video),
        ], capture_output=True)
        if gp_conversion.returncode == 0:
            gp_playback_path = gp_browser_video
        else:
            gp_browser_video.unlink(missing_ok=True)
            print("H.264 conversion unavailable; original MP4 remains available.")
    elif GP_PREPARE_BROWSER_VIDEO:
        print("ffmpeg not found. Download stabilized.mp4 for playback in a local video player.")
    print(f"Playback: {gp_playback_path}")
else:
    print("No video was written. Check GP_SAVE_VIDEO and the run manifest.")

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

