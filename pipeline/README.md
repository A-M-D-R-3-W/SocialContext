# Run the pipeline locally

You need Windows, Python 3.10–3.12, and Git. For NVIDIA, use an up-to-date GPU driver.
Setup and the first run need internet access.

Run the commands below in **PowerShell from the repository root**.

## 1. Set up once

```powershell
powershell -ExecutionPolicy Bypass -File .\pipeline\setup.ps1
```

This creates a local Python environment and installs the dependencies.

For CPU only, use this instead:

```powershell
powershell -ExecutionPolicy Bypass -File .\pipeline\setup.ps1 -Device cpu
```

## 2. Run a quick test

```powershell
.\pipeline\.venv\Scripts\python.exe .\pipeline\yolo26_socialcontextpipeline_simplified.py --max-frames 10
```

This processes ten frames of the included sample video. Remove `--max-frames 10`
to process the whole video.

From the `pipeline/` directory, you can also run
`.\.venv\Scripts\python.exe -m social_context --max-frames 10`.

For the CPU environment:

```powershell
.\pipeline\.venv-cpu\Scripts\python.exe .\pipeline\yolo26_socialcontextpipeline_simplified.py --device cpu --max-frames 10
```

CPU processing is slower. If you already ran NVIDIA setup, you can use its
environment with `--device cpu` too.

## Use your own video

```powershell
.\pipeline\.venv\Scripts\python.exe .\pipeline\yolo26_socialcontextpipeline_simplified.py --video "C:\videos\input.mp4"
```

Results are saved in a new folder under `pipeline/video_outputs/`, including the
annotated video and prediction files.

## Pipeline settings

Edit `pipeline/social_context/settings.py` for video selection, output flags, and model paths.
Grouping thresholds and colors remain in `pipeline/social_context/analysis/grouping.py`.
Bundled model weights are stored in `pipeline/models/`.
JointBDOE attribution and license are in [models/JointBDOE-NOTICE.md](models/JointBDOE-NOTICE.md).

The entry script exposes `main(argv=None)`. Importing it does not parse arguments,
load models, or change the working directory.

## Test startup and video execution

```powershell
.\pipeline\.venv\Scripts\python.exe -m unittest discover -s .\pipeline\tests -v
```

These tests cover startup options, device selection, frame selection, output
records, interruption, and failure cleanup without loading inference models.
