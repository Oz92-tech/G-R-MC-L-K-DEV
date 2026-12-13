"""Shared Windows/Linux ONNX Runtime GPU helper (bridges PyTorch cu12/cuDNN9 DLLs)."""

from __future__ import annotations

import logging
import os
from pathlib import Path

logger = logging.getLogger("retail_vision.onnx")

_DLLS_CONFIGURED = False


def ensure_onnx_cuda_dlls() -> None:
    """Register PyTorch's bundled CUDA/cuDNN DLL directory so onnxruntime-gpu loads CUDA EP."""
    global _DLLS_CONFIGURED
    if _DLLS_CONFIGURED:
        return
    _DLLS_CONFIGURED = True
    try:
        import torch

        torch_lib = Path(torch.__file__).resolve().parent / "lib"
        if torch_lib.exists():
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(str(torch_lib))
            cur_path = os.environ.get("PATH", "")
            if str(torch_lib) not in cur_path:
                os.environ["PATH"] = str(torch_lib) + os.pathsep + cur_path
    except Exception as exc:
        logger.debug("Could not register torch/lib for ONNX CUDA: %s", exc)


def has_onnx_cuda() -> bool:
    """Return True if onnxruntime reports CUDAExecutionProvider after DLL registration."""
    ensure_onnx_cuda_dlls()
    try:
        import onnxruntime as ort

        return "CUDAExecutionProvider" in ort.get_available_providers()
    except Exception:
        return False


def get_onnx_providers(prefer_cuda: bool = True) -> list[str]:
    """Return ordered ONNX Runtime execution providers."""
    ensure_onnx_cuda_dlls()
    if prefer_cuda and has_onnx_cuda():
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]
