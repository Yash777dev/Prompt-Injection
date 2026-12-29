"""Environment, hardware, Git, and memory snapshot helpers for M6 reports."""
from __future__ import annotations

import importlib.metadata
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.final_evaluation.fixtures import REPO_ROOT


def _package_version(distribution_name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(distribution_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _node_version(repo_root: Path) -> Optional[str]:
    try:
        completed = subprocess.run(
            ["node", "--version"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except Exception:
        return None
    if completed.returncode != 0:
        return None
    if completed.stderr.strip():
        return None
    return completed.stdout.strip() or None


def _git_output(repo_root: Path, args: List[str]) -> Optional[str]:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except Exception:
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout


def collect_git_state(repo_root: Optional[Path] = None) -> Dict[str, Any]:
    """Read-only snapshot of Git branch/HEAD/working-tree state."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    branch = _git_output(root, ["branch", "--show-current"])
    head = _git_output(root, ["rev-parse", "HEAD"])
    status = _git_output(root, ["status", "--porcelain"])
    lines = [line for line in (status or "").splitlines() if line.strip()]
    staged = [line for line in lines if not line.startswith("??") and line[0] != " "]
    modified_tracked = [
        line for line in lines if not line.startswith("??") and line[0] == " "
    ]
    untracked = [line for line in lines if line.startswith("??")]
    return {
        "branch": branch.strip() if branch else None,
        "head": head.strip() if head else None,
        "working_tree_clean": len(lines) == 0,
        "staged_count": len(staged),
        "modified_tracked_count": len(modified_tracked),
        "untracked_count": len(untracked),
        "status_porcelain": lines[:200],
    }


def collect_environment(repo_root: Optional[Path] = None) -> Dict[str, Any]:
    """Collect hardware, runtime, package, and Git state for reproducibility."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    packages: Dict[str, Optional[str]] = {
        "numpy": _package_version("numpy"),
        "onnxruntime": _package_version("onnxruntime"),
        "tokenizers": _package_version("tokenizers"),
        "scikit-learn": _package_version("scikit-learn"),
        "scipy": _package_version("scipy"),
        "fastapi": _package_version("fastapi"),
        "pydantic": _package_version("pydantic"),
        "PyMuPDF": _package_version("PyMuPDF"),
        "python-docx": _package_version("python-docx"),
        "beautifulsoup4": _package_version("beautifulsoup4"),
        "Pillow": _package_version("Pillow"),
        "pytest": _package_version("pytest"),
        "httpx": _package_version("httpx"),
        "psutil": _package_version("psutil"),
    }
    try:
        import psutil

        logical_cpus = psutil.cpu_count(logical=True)
        physical_cpus = psutil.cpu_count(logical=False)
        total_memory_gb = round(psutil.virtual_memory().total / (1024 ** 3), 2)
    except Exception:
        logical_cpus = os.cpu_count()
        physical_cpus = None
        total_memory_gb = None
    processor = platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER") or None
    return {
        "platform": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": processor,
        "cpu_count_logical": logical_cpus,
        "cpu_count_physical": physical_cpus,
        "memory_total_gb": total_memory_gb,
        "python_version": sys.version.split()[0],
        "python_implementation": platform.python_implementation(),
        "python_executable_hint": Path(sys.executable).name,
        "node_version": _node_version(root),
        "packages": packages,
        "git": collect_git_state(root),
        "evaluation_environment_note": (
            "Hardware/runtime values describe the evaluation host at the time the "
            "report was generated; latency and memory numbers are host-specific."
        ),
    }


def memory_snapshot() -> Dict[str, Any]:
    """Return process memory usage in MiB (peak working set when available)."""
    snapshot: Dict[str, Any] = {
        "available": False,
        "rss_mb": None,
        "vms_mb": None,
        "peak_wset_mb": None,
    }
    try:
        import psutil

        process = psutil.Process(os.getpid())
        info = process.memory_info()
        snapshot["available"] = True
        snapshot["rss_mb"] = round(info.rss / (1024 ** 2), 2)
        snapshot["vms_mb"] = round(info.vms / (1024 ** 2), 2)
        peak = getattr(info, "peak_wset", None)
        if peak is not None:
            snapshot["peak_wset_mb"] = round(peak / (1024 ** 2), 2)
    except Exception:
        pass
    return snapshot


__all__ = [
    "collect_environment",
    "collect_git_state",
    "memory_snapshot",
]
