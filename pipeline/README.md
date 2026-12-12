# Run the pipeline locally

You need Windows, Python 3.10–3.12, Git, and an NVIDIA GPU with an up-to-date driver.
Setup and the first run need internet access.

Run the commands below in **PowerShell from the repository root**.

## 1. Set up once

```powershell
powershell -ExecutionPolicy Bypass -File .\pipeline\setup-nvidia.ps1
```

This creates a local Python environment and installs the dependencies.

## 2. Run a quick test

```powershell
.\pipeline\.venv\Scripts\python.exe .\pipeline\yolo26_socialcontextpipeline_simplified.py --max-frames 10
```

This processes ten frames of the included sample video. Remove `--max-frames 10`
to process the whole video.

## Use your own video

```powershell
.\pipeline\.venv\Scripts\python.exe .\pipeline\yolo26_socialcontextpipeline_simplified.py --video "C:\videos\input.mp4"
```

Results are saved in a new folder under `pipeline/video_outputs/`, including the
annotated video and prediction files.
