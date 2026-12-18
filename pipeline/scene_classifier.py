"""Frame-level inference for the trained scene-classification model."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import torch
from PIL import Image
from torchvision import models as scene_models
from torchvision import transforms as scene_transforms

if TYPE_CHECKING:
    import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "resnet18_scene_classifier.pth"

SCENE_RESIZE_SIZE = 256
SCENE_INPUT_SIZE = 224
SCENE_MEAN = (0.485, 0.456, 0.406)
SCENE_STD = (0.229, 0.224, 0.225)


class SceneClassifier:
    """Load the scene model once and classify BGR video frames."""

    def __init__(self, model_path: Path, device: "torch.device") -> None:
        checkpoint = torch.load(
            model_path,
            map_location="cpu",
            weights_only=True,
        )
        self.classes = tuple(checkpoint["class_names"])
        self.device = device
        self.model = scene_models.resnet18(
            weights=None,
            num_classes=len(self.classes),
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model = self.model.to(device).eval()
        self.transform = scene_transforms.Compose([
            scene_transforms.Resize(SCENE_RESIZE_SIZE),
            scene_transforms.CenterCrop(SCENE_INPUT_SIZE),
            scene_transforms.ToTensor(),
            scene_transforms.Normalize(SCENE_MEAN, SCENE_STD),
        ])

    @torch.inference_mode()
    def predict(self, frame_bgr: "np.ndarray") -> dict[str, object]:
        """Return the raw model prediction for one BGR frame."""
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        inputs = self.transform(Image.fromarray(frame_rgb)).unsqueeze(0).to(self.device)
        logits = self.model(inputs)
        probabilities = torch.softmax(logits, dim=1)
        confidence, class_id = probabilities[0].max(dim=0)
        class_id = int(class_id.item())
        return {
            "class_id": class_id,
            "label": self.classes[class_id],
            "confidence": float(confidence.item()),
        }


def load_scene_classifier(
    device: "torch.device",
    model_path: Path = DEFAULT_MODEL_PATH,
) -> SceneClassifier:
    """Load the scene model using a device selected by the application."""
    return SceneClassifier(model_path, device)
