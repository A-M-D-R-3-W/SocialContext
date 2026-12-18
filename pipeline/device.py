"""Shared CPU, NVIDIA CUDA, and AMD ROCm device selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


SUPPORTED_DEVICES = ("auto", "cpu", "cuda", "cuda:0")


@dataclass(frozen=True)
class DeviceInfo:
    """The selected PyTorch device and the backend used to provide it."""

    device: "torch.device"
    backend: str
    gpu_name: str | None


def _backend_name(torch_module) -> str | None:
    """Identify the supported accelerator behind PyTorch's ``torch.cuda`` API."""
    if getattr(torch_module.version, "hip", None) is not None:
        return "radeon"
    if getattr(torch_module.version, "cuda", None) is not None:
        return "nvidia"
    return None


def _cpu_info(torch_module) -> DeviceInfo:
    return DeviceInfo(torch_module.device("cpu"), "cpu", None)


def select_device(requested_device: str) -> DeviceInfo:
    """Select a requested device, falling back to CPU only for ``auto``.

    ROCm exposes AMD GPUs through PyTorch's ``torch.cuda`` device namespace.
    Therefore both NVIDIA CUDA and AMD ROCm use ``cuda``/``cuda:0`` as the
    PyTorch device string; the backend label distinguishes them.
    """
    import torch

    if requested_device not in SUPPORTED_DEVICES:
        supported = ", ".join(SUPPORTED_DEVICES)
        raise ValueError(f"Unsupported device {requested_device!r}. Use one of: {supported}.")

    if requested_device == "cpu":
        return _cpu_info(torch)

    if requested_device == "auto":
        if not torch.cuda.is_available():
            return _cpu_info(torch)

        backend = _backend_name(torch)
        if backend is None:
            # Automatic selection must remain usable on an unrecognized setup.
            return _cpu_info(torch)
        requested_device = "cuda:0"
    else:
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"Requested device {requested_device} is unavailable. "
                "Check the GPU driver and PyTorch installation."
            )
        backend = _backend_name(torch)
        if backend is None:
            raise RuntimeError(
                "The requested CUDA device is available, but the PyTorch "
                "installation is not identified as CUDA or ROCm."
            )

    device = torch.device("cuda:0" if requested_device == "cuda" else requested_device)
    if device.type != "cuda":
        raise ValueError("Supported devices are auto, cpu, cuda, and cuda:0.")

    torch.cuda.set_device(device)
    return DeviceInfo(device, backend, torch.cuda.get_device_name(device))
