"""Load the trained scene classifier and predict labels for BGR frames."""

import cv2
import torch
from torchvision import models as gp_scene_models, transforms as gp_scene_transforms
from PIL import Image

from ..settings import (
    GP_SCENE_MODEL_NAME,
    GP_SCENE_RESIZE_SIZE,
    GP_SCENE_INPUT_SIZE,
    GP_SCENE_MEAN,
    GP_SCENE_STD,
)


class GPSceneClassifier:
    def __init__(self, device, model_path):
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
        self.classes = checkpoint["class_names"]

        self.device = device
        self.model = gp_scene_models.get_model(
            GP_SCENE_MODEL_NAME, weights=None, num_classes=len(self.classes)
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model = self.model.to(self.device).eval()
        del checkpoint

        # Match SceneClassifier.ipynb's validation/test preprocessing (no random augmentation).
        self.transform = gp_scene_transforms.Compose([
            gp_scene_transforms.Resize(GP_SCENE_RESIZE_SIZE),
            gp_scene_transforms.CenterCrop(GP_SCENE_INPUT_SIZE),
            gp_scene_transforms.ToTensor(),
            gp_scene_transforms.Normalize(GP_SCENE_MEAN, GP_SCENE_STD),
        ])

    @torch.inference_mode()
    def predict(self, frame_bgr):
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        inputs = self.transform(Image.fromarray(frame_rgb)).unsqueeze(0).to(self.device)
        logits = self.model(inputs)
        probabilities = torch.softmax(logits, dim=1)
        confidence, class_id = probabilities[0].max(dim=0)
        class_id = int(class_id.item())
        return {"class_id": class_id, "label": self.classes[class_id],
                "confidence": float(confidence.item())}
