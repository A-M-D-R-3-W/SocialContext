# DINOv3 Activity Classifier

The classifier uses a DINOv3 backbone to score one RGB group crop for six activities: conversation, walking,
standing, sitting, studying, and queueing. Multiple activities can be predicted
for the same crop. The pipeline can pass an image path or a PIL image to
`predict()`.

## Setup

Run from the repository root in a Python virtual environment.

```sh
python -m pip install -r activity/requirements.txt
```

### Model files

| File or directory | Purpose | Availability |
| --- | --- | --- |
| `activity/weights/classifier.pt` | Trained activity classification head | A public checkpoint download is currently unavailable. |
| `activity/weights/dinov3-vits16-pretrain-lvd1689m/` | Pretrained vision backbone and image processor | Access is available through the [DINOv3 model page](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m). |

The module loads both artifacts from disk. With Hugging Face access to the backbone, the following commands download it to the expected location.

```sh
hf auth login
hf download facebook/dinov3-vits16-pretrain-lvd1689m --local-dir activity/weights/dinov3-vits16-pretrain-lvd1689m
```

## Run on one crop

With both model artifacts in place, run from the repository root.

```sh
python activity/activity.py /path/to/group_crop.jpg
```

From Python at the repository root:

```python
from activity.activity import predict

result = predict("/path/to/group_crop.jpg")
print(result["predicted_labels"])
```

The result contains `scores` for all six activities, `predicted_labels` at or
above the checkpoint threshold (0.5 by default), and the highest-scoring label
and its confidence as `top_label` and `top_confidence`.
