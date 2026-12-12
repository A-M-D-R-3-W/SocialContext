"""Parse command-line inputs and configure the pipeline process."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    import torch


@dataclass
class GPCommandLineOptions:
    video_path: Path
    output_root: Path
    device: str
    max_frames: int | None


def gp_parse_runtime_options(
    workdir: Path, argv: Sequence[str] | None = None
) -> GPCommandLineOptions:
    """Resolve input/output paths against the caller's current directory."""
    parser = argparse.ArgumentParser(
        description="Run the social context pipeline locally on CPU or NVIDIA GPU."
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=workdir / "video_input/Berkeley Campus Tour - 4m38s-4m50s.mp4",
    )
    parser.add_argument("--output", type=Path, default=workdir / "video_outputs")
    parser.add_argument(
        "--device",
        default="auto",
        help="auto (default), cpu, or an NVIDIA device such as cuda:0.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        help="Limit processed frames for a quick functionality test.",
    )
    args = parser.parse_args(argv)
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be a positive integer")

    # Resolve these before configuring the working directory for model paths.
    video_path = args.video.expanduser().resolve()
    if not video_path.is_file():
        parser.error(f"Video not found: {video_path}")
    output_root = args.output.expanduser().resolve()
    return GPCommandLineOptions(video_path, output_root, args.device, args.max_frames)


def gp_configure_runtime(workdir: Path) -> Path:
    """Set cache environment defaults, change cwd, and return the cache root."""
    cache_root = workdir / ".cache"
    os.environ.setdefault("HF_HOME", str(cache_root / "huggingface"))
    os.environ.setdefault("YOLO_CONFIG_DIR", str(cache_root / "ultralytics"))
    os.environ.setdefault("MPLCONFIGDIR", str(cache_root / "matplotlib"))
    os.chdir(workdir)
    return cache_root


def gp_select_device(requested_device: str) -> tuple[torch.device, str | None]:
    """Select CPU/NVIDIA execution and set the current CUDA device when needed."""
    # Keep argument parsing, --help, and module imports independent of PyTorch.
    import torch

    if requested_device == "auto":
        requested_device = "cpu"
        if torch.cuda.is_available():
            requested_device = "cuda:0"

    device = torch.device(requested_device)
    gpu_name = None
    if device.type == "cuda":
        if torch.version.hip is not None:
            raise ValueError("AMD GPU support is not enabled yet. Use --device cpu.")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Check your NVIDIA setup or use --device cpu.")
        if device.index is None:
            device = torch.device("cuda:0")
        torch.cuda.set_device(device)
        gpu_name = torch.cuda.get_device_name(device)
    elif device.type == "cpu":
        device = torch.device("cpu")
    else:
        raise ValueError("Supported devices are auto, cpu, and NVIDIA CUDA devices.")
    return device, gpu_name
