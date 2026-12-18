"""Activity recognition for the final social-context pipeline.

Place next to this file:
  - classifier.pt
  - dinov3-vits16-pretrain-lvd1689m/

Usage:
    from activity import predict

    # group_crop = path or PIL Image from Andrew's group detector
    out = predict(group_crop)

    out["scores"]             # {label: probability} for all 6 activities
    out["predicted_labels"]   # labels with score >= 0.5 (multi-label)
    out["top_label"]          # highest-scoring label
    out["top_confidence"]

Labels: conversation, walking, standing, sitting, studying, queueing
"""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image
from torch import nn
from transformers import AutoImageProcessor, AutoModel

HERE = Path(__file__).resolve().parent
LABELS = ("conversation", "walking", "standing", "sitting", "studying", "queueing")
THRESHOLD = 0.5

_clf = None


class _Head(nn.Module):
    def __init__(self, d: int, n: int):
        super().__init__()
        self.fc = nn.Linear(d, n)

    def forward(self, x):
        return self.fc(x)


def _find_classifier() -> Path:
    for p in (HERE / "classifier.pt", HERE / "weights" / "classifier.pt"):
        if p.exists():
            return p
    raise FileNotFoundError("Put classifier.pt next to activity.py")


def _backbone_source() -> str:
    for local in (
        HERE / "dinov3-vits16-pretrain-lvd1689m",
        HERE / "weights" / "dinov3-vits16-pretrain-lvd1689m",
    ):
        if (local / "config.json").exists():
            return str(local)
    raise FileNotFoundError(
        "Put folder dinov3-vits16-pretrain-lvd1689m next to activity.py"
    )


def _load():
    global _clf
    if _clf is not None:
        return _clf

    path = _find_classifier()
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload["state_dict"] if "state_dict" in payload else payload
    labels = list(payload.get("labels", LABELS))
    thr = float(payload.get("decision_threshold", THRESHOLD))
    src = _backbone_source()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = AutoImageProcessor.from_pretrained(src, local_files_only=True)
    backbone = AutoModel.from_pretrained(src, local_files_only=True)
    backbone.to(device).eval()
    for p in backbone.parameters():
        p.requires_grad = False

    w = state["fc.weight"]
    head = _Head(int(w.shape[1]), int(w.shape[0]))
    head.load_state_dict(state)
    head.eval()

    _clf = {
        "processor": processor,
        "backbone": backbone,
        "head": head,
        "labels": labels,
        "threshold": thr,
        "device": device,
    }
    return _clf


@torch.inference_mode()
def predict(group_crop, threshold: float | None = None) -> dict:
    """group_crop: image path or PIL Image → scores + predicted_labels."""
    m = _load()
    thr = m["threshold"] if threshold is None else float(threshold)
    image = (
        group_crop.convert("RGB")
        if isinstance(group_crop, Image.Image)
        else Image.open(group_crop).convert("RGB")
    )
    inputs = m["processor"](images=image, return_tensors="pt")
    inputs = {k: v.to(m["device"]) for k, v in inputs.items()}
    cls = m["backbone"](**inputs).last_hidden_state[:, 0].float().cpu()
    probs = torch.sigmoid(m["head"](cls))[0].tolist()
    scores = {lab: float(probs[i]) for i, lab in enumerate(m["labels"])}
    return {
        "scores": scores,
        "predicted_labels": [lab for lab, s in scores.items() if s >= thr],
        "top_label": max(scores, key=scores.get),
        "top_confidence": max(scores.values()),
    }


if __name__ == "__main__":
    import json
    import sys

    if len(sys.argv) < 2:
        print("usage: python activity.py <group_crop.jpg>")
        raise SystemExit(1)
    print(json.dumps(predict(sys.argv[1]), indent=2))
