"""Importable group-activity inference for the social-context pipeline.

The activity model files are expected under ``models/`` next to this file:

  - ``models/classifier.pt``
  - ``models/dinov3-vits16-pretrain-lvd1689m/``

The caller selects the execution device and passes it to
``load_activity_classifier``. This module does not detect or select GPUs.
"""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image
from torch import nn

HERE = Path(__file__).resolve().parent
MODEL_ROOT = HERE / "models"
LABELS = ("conversation", "walking", "standing", "sitting", "studying", "queueing")
THRESHOLD = 0.5


# Build the linear multi-label classification head used by the checkpoint.
class _Head(nn.Module):
    def __init__(self, d: int, n: int):
        super().__init__()
        self.fc = nn.Linear(d, n)

    def forward(self, x):
        return self.fc(x)


# Find the activity classifier checkpoint in the project model directory.
def _find_classifier() -> Path:
    path = MODEL_ROOT / "classifier.pt"
    if path.exists():
        return path
    raise FileNotFoundError(f"Put classifier.pt in {MODEL_ROOT}")


# Find the local DINOv3 backbone used by the activity classifier.
def _backbone_source() -> str:
    path = MODEL_ROOT / "dinov3-vits16-pretrain-lvd1689m"
    if (path / "config.json").exists():
        return str(path)
    raise FileNotFoundError(
        f"Put dinov3-vits16-pretrain-lvd1689m in {MODEL_ROOT}"
    )


# Hold the loaded activity model and perform one-image multi-label inference.
class ActivityClassifier:
    """Run activity inference using a caller-selected PyTorch device."""

    def __init__(self, *, processor, backbone, head, labels, threshold, device):
        self.processor = processor
        self.backbone = backbone
        self.head = head
        self.labels = tuple(labels)
        self.threshold = float(threshold)
        self.device = device

    # Classify one group crop and return raw scores plus thresholded labels.
    @torch.inference_mode()
    def predict(self, group_crop, threshold: float | None = None) -> dict:
        """Classify a path or PIL image containing one detected group."""
        thr = self.threshold if threshold is None else float(threshold)
        if isinstance(group_crop, Image.Image):
            image = group_crop.convert("RGB")
        else:
            with Image.open(group_crop) as source:
                image = source.convert("RGB")

        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        cls = self.backbone(**inputs).last_hidden_state[:, 0].float()
        probs = torch.sigmoid(self.head(cls))[0].detach().cpu().tolist()
        scores = {
            label: float(probs[index])
            for index, label in enumerate(self.labels)
        }
        return {
            "scores": scores,
            "predicted_labels": [
                label for label, score in scores.items() if score >= thr
            ],
            "top_label": max(scores, key=scores.get),
            "top_confidence": max(scores.values()),
        }


# Load the activity backbone and head on the device selected by the caller.
def load_activity_classifier(device: torch.device | str) -> ActivityClassifier:
    """Load the activity model without performing device detection."""
    selected_device = torch.device(device)
    path = _find_classifier()
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload["state_dict"] if "state_dict" in payload else payload
    labels = list(payload.get("labels", LABELS))
    threshold = float(payload.get("decision_threshold", THRESHOLD))
    source = _backbone_source()

    from transformers import AutoImageProcessor, AutoModel

    processor = AutoImageProcessor.from_pretrained(source, local_files_only=True)
    backbone = AutoModel.from_pretrained(source, local_files_only=True)
    backbone.to(selected_device).eval()
    for parameter in backbone.parameters():
        parameter.requires_grad = False

    weights = state["fc.weight"]
    head = _Head(int(weights.shape[1]), int(weights.shape[0]))
    head.load_state_dict(state)
    head.to(selected_device).eval()

    return ActivityClassifier(
        processor=processor,
        backbone=backbone,
        head=head,
        labels=labels,
        threshold=threshold,
        device=selected_device,
    )
