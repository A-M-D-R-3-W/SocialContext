# Run the Social Context Recognition pipeline

## 1. Install dependencies

Use Python 3.12 and Git. The first run needs internet access to fetch pinned
Depth Anything 3 and JointBDOE source code from GitHub and download the Depth
Anything 3 model from Hugging Face. The pipeline caches source checkouts under
`pipeline/.cache/`.

Clone the repository and run the remaining commands from its root.

```sh
git clone https://github.com/A-M-D-R-3-W/SocialContext.git
cd SocialContext
```

**macOS or Linux**

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r pipeline/requirements.txt
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r pipeline/requirements.txt
```

On Windows, use `.\.venv\Scripts\python.exe` in place of `python` in the run
commands below.

## 2. Download the DINOv3 backbone

[Download the pretrained DINOv3 backbone ZIP](https://github.com/A-M-D-R-3-W/SocialContext/releases/download/dinov3-backbone/dinov3-vits16-pretrain-lvd1689m.zip)
and extract it into `pipeline/models/`. Check that
`pipeline/models/dinov3-vits16-pretrain-lvd1689m/` contains `config.json`,
`preprocessor_config.json`, `model.safetensors`, and `LICENSE.md`.

The repository already includes the trained activity head
(`pipeline/models/classifier.pt)) and the scene, person detection,
ground segmentation, and body orientation checkpoints.

## 3. Run the example

Process the first 60 frames of the bundled campus video on CPU.

```sh
python pipeline/main.py --device cpu --max-frames 60
```

Omit `--max-frames` to run the full clip. Use `--video` with a path to process
another video and `--output` to choose the results folder. The default device
is `auto`. Use `--device cuda:0` with a compatible CUDA or ROCm PyTorch installation.

### macOS OpenMP startup error

If macOS reports that `libomp.dylib` is already initialized, run the test with
PyTorch’s OpenMP library. Run these commands from the repository root in the
activated environment.

```sh
torch_lib=$(python -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("torch").origin).parent / "lib")')
DYLD_LIBRARY_PATH="$torch_lib" HF_HOME="$PWD/pipeline/.cache/huggingface" \
  python pipeline/main.py --device cpu --max-frames 60
```

## 4. Inspect the outputs

Each run creates a folder under `pipeline/video_outputs/` by default.

- `stabilized.mp4` contains the annotated video. If `ffmpeg` is available on
  `PATH`, the pipeline also attempts to write `stabilized_browser.mp4`.
- `predictions.jsonl` contains per-frame scene predictions, detected groups,
  and activity results for observed groups when inference succeeds. The video
  displays a smoothed scene label and the positive activity predictions with
  their scores.
- `run_manifest.json` records settings, device, and frame counts.

The example reproduces pipeline inference with the supplied weights. The
paper’s training and held-out evaluation are separate from this video demo.
