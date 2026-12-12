"""Load Depth Anything 3 and normalize depth predictions using visible ground."""

import cv2
import numpy as np
import torch
from depth_anything_3.api import DepthAnything3

from ..settings import GP_DA3_PROCESS_RES, GP_DA3_FLOOR_MEDIAN_Z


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


class GPDepthEstimator:
    def __init__(self, device, weights):
        self.model = GPLocalDepthAnything3.from_pretrained(weights).to(device).eval()

    def predict(self, rgb, ground_interior):
        h, w = rgb.shape[:2]
        with torch.inference_mode():
            prediction = self.model.inference(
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
