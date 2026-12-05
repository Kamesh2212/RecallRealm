"""Hardware and software description recorded with every run."""

from __future__ import annotations

import os
import platform
import subprocess

import psutil


def _gpu() -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5,
        )
        return out.stdout.strip() or "none"
    except Exception:
        return "none"


def _cpu() -> str:
    # platform.processor() queries WMI on Windows, which sometimes fails.
    try:
        return platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", "?")
    except Exception:
        return os.environ.get("PROCESSOR_IDENTIFIER", "?")


def describe() -> dict:
    vm = psutil.virtual_memory()
    return {
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "cpu": _cpu(),
        "cpu_logical": psutil.cpu_count(),
        "cpu_physical": psutil.cpu_count(logical=False),
        "ram_gb": round(vm.total / 2**30, 1),
        "gpu": _gpu(),
        "python": platform.python_version(),
    }
