"""Direct runner for the official MuseTalk 1.5 inference pipeline.

MuseTalk is intentionally installed in its own CUDA/PyTorch environment. This
adapter prepares a per-job YAML, performs the CUDA/weights preflight, runs the
upstream inference command, and copies a verified MP4 back to Lipsic.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import yaml

from .config import settings


class MuseTalkConfigurationError(RuntimeError):
    pass


def _run_checked(command: list[str], *, cwd: Path, env: dict[str, str], timeout: int) -> subprocess.CompletedProcess:
    result = subprocess.run(command, cwd=str(cwd), env=env, capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        details = (result.stderr or result.stdout or "No diagnostic output")[-8000:]
        raise RuntimeError(f"MuseTalk command failed ({result.returncode}): {details}")
    return result


def _resolve_path(root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return (root / path if not path.is_absolute() else path).resolve()


def _require_file(path: Path, label: str, *, minimum_bytes: int = 1) -> None:
    if not path.is_file() or path.stat().st_size < minimum_bytes:
        raise MuseTalkConfigurationError(f"MuseTalk {label} is missing or too small: {path}")


def render_with_musetalk(portrait: Path, audio: Path, output_video: Path) -> None:
    root_value = settings.LIPSIC_MUSETALK_ROOT.strip()
    if not root_value:
        raise MuseTalkConfigurationError(
            "LIPSIC_ENGINE_BACKEND=musetalk requires LIPSIC_MUSETALK_ROOT to point "
            "to a verified MuseTalk checkout."
        )

    root = Path(root_value).expanduser().resolve()
    script = root / "scripts" / "inference.py"
    inference_config = _resolve_path(root, settings.LIPSIC_MUSETALK_INFERENCE_CONFIG)
    _require_file(script, "inference script")
    _require_file(inference_config, "inference config")

    required = {
        "unet model": root / "models/musetalkV15/unet.pth",
        "unet config": root / "models/musetalkV15/musetalk.json",
        "whisper directory": root / "models/whisper",
        "syncnet weights": root / "models/syncnet/latentsync_syncnet.pt",
        "DWPose weights": root / "models/dwpose/dw-ll_ucoco_384.pth",
        "face parser weights": root / "models/face-parse-bisent/79999_iter.pth",
        "face parser config": root / "models/face-parse-bisent/resnet18-5c106cde.pth",
        "VAE config": root / "models/sd-vae/config.json",
    }
    for label, path in required.items():
        if path.is_dir():
            if not any(path.iterdir()):
                raise MuseTalkConfigurationError(f"MuseTalk {label} directory is empty: {path}")
        else:
            _require_file(path, label, minimum_bytes=1024)

    portrait = portrait.resolve()
    audio = audio.resolve()
    if not portrait.is_file() or not audio.is_file():
        raise MuseTalkConfigurationError("MuseTalk portrait and audio inputs must both exist.")
    output_video.parent.mkdir(parents=True, exist_ok=True)
    work_dir = output_video.parent / "musetalk_work"
    work_dir.mkdir(parents=True, exist_ok=True)
    task_config = work_dir / "inference.yaml"
    result_dir = work_dir / "results"
    result_dir.mkdir(parents=True, exist_ok=True)

    with inference_config.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    if not isinstance(config, dict):
        raise MuseTalkConfigurationError("MuseTalk inference config must contain a YAML mapping.")
    config["task_0"] = {
        "video_path": str(portrait),
        "audio_path": str(audio),
        "result_name": "lipsic_musetalk",
    }
    with task_config.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False, allow_unicode=True)

    python_executable = settings.LIPSIC_MUSETALK_PYTHON.strip() or "python"
    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    cuda_check = _run_checked(
        [python_executable, "-c", "import torch; print('cuda' if torch.cuda.is_available() else 'cpu')"],
        cwd=root, env=env, timeout=60,
    )
    if cuda_check.stdout.strip().splitlines()[-1:] != ["cuda"]:
        raise MuseTalkConfigurationError(
            "MuseTalk did not detect a CUDA GPU. Do not fall back to CPU; run the backend on an NVIDIA GPU worker."
        )

    command = [
        python_executable, "-m", "scripts.inference",
        "--inference_config", str(task_config),
        "--result_dir", str(result_dir),
        "--unet_model_path", str(root / "models/musetalkV15/unet.pth"),
        "--unet_config", str(root / "models/musetalkV15/musetalk.json"),
        "--whisper_dir", str(root / "models/whisper"),
        "--vae_type", "sd-vae",
        "--version", "v15",
        "--fps", str(settings.LIPSIC_FPS),
        "--batch_size", str(settings.LIPSIC_MUSETALK_BATCH_SIZE),
        "--ffmpeg_path", shutil.which("ffmpeg") or "ffmpeg",
    ]
    if settings.LIPSIC_MUSETALK_FLOAT16:
        command.append("--use_float16")
    _run_checked(command, cwd=root, env=env, timeout=settings.LIPSIC_MUSETALK_TIMEOUT_SECONDS)

    candidates = sorted(result_dir.glob("**/*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
    generated = next((path for path in candidates if path.stat().st_size >= 10_000), None)
    if generated is None:
        raise RuntimeError(f"MuseTalk finished without producing a valid MP4 under {result_dir}.")
    shutil.copy2(generated, output_video)
