"""MuseTalk 1.5 adapter with explicit task config, model checks, and safe image cleanup."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import yaml

from .config import settings


class MuseTalkConfigurationError(RuntimeError):
    pass


def _checked(command: list[str], *, cwd: Path, env: dict[str, str], timeout: int) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(command, cwd=str(cwd), env=env, capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        detail = (result.stderr or result.stdout or "MuseTalk produced no diagnostic output")[-8000:]
        raise RuntimeError(f"MuseTalk command failed ({result.returncode}): {detail}")
    return result


def _find_mp4(root: Path, started_at: float) -> Path | None:
    candidates = [p for p in root.glob("**/*.mp4") if p.is_file() and p.stat().st_size >= 10_000 and p.stat().st_mtime >= started_at]
    return max(candidates, key=lambda p: p.stat().st_mtime) if candidates else None


def _resolve(root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else root / path


def required_model_files() -> dict[str, int]:
    """Return official MuseTalk 1.5 runtime files and conservative minimum sizes."""
    return {
        settings.LIPSIC_MUSETALK_UNET: 1024,
        settings.LIPSIC_MUSETALK_UNET_CONFIG: 128,
        f"{settings.LIPSIC_MUSETALK_VAE_DIR}/config.json": 128,
        f"{settings.LIPSIC_MUSETALK_VAE_DIR}/diffusion_pytorch_model.bin": 1024,
        f"{settings.LIPSIC_MUSETALK_WHISPER_DIR}/config.json": 128,
        f"{settings.LIPSIC_MUSETALK_WHISPER_DIR}/pytorch_model.bin": 1024,
        f"{settings.LIPSIC_MUSETALK_WHISPER_DIR}/preprocessor_config.json": 128,
        f"{settings.LIPSIC_MUSETALK_DWPOSE_DIR}/dw-ll_ucoco_384.pth": 1024,
        f"{settings.LIPSIC_MUSETALK_SYNCNET_DIR}/latentsync_syncnet.pt": 1024,
        f"{settings.LIPSIC_MUSETALK_FACE_PARSE_DIR}/79999_iter.pth": 1024,
        f"{settings.LIPSIC_MUSETALK_FACE_PARSE_DIR}/resnet18-5c106cde.pth": 1024,
    }


def missing_model_files(root: Path) -> list[Path]:
    return [path for relative, minimum in required_model_files().items()
            if not (path := _resolve(root, relative)).is_file() or path.stat().st_size < minimum]


def _write_config(source: Path, destination: Path, portrait: Path, audio: Path, task_id: str) -> None:
    loaded = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
    if not isinstance(loaded, dict):
        raise MuseTalkConfigurationError("MuseTalk inference config must contain task mappings.")
    template: Any = loaded.get(task_id)
    if not isinstance(template, dict):
        template = next((value for value in loaded.values() if isinstance(value, dict)), None)
    if not isinstance(template, dict):
        raise MuseTalkConfigurationError(f"MuseTalk task {task_id!r} was not found in {source}.")
    task = dict(template)
    task["video_path"] = str(portrait.resolve())
    task["audio_path"] = str(audio.resolve())
    task["result_name"] = "lipsic_musetalk.mp4"
    destination.write_text(yaml.safe_dump({task_id: task}, sort_keys=False), encoding="utf-8")


def _safe_inference_script(source: Path, destination: Path) -> None:
    """Patch only upstream's image-path cleanup bug in a per-job copy."""
    text = source.read_text(encoding="utf-8")
    lines: list[str] = []
    for line in text.splitlines(keepends=True):
        if re.match(r"^(\s*)shutil\.rmtree\(save_dir_full\)\s*$", line.rstrip("\n")):
            indent = line[: len(line) - len(line.lstrip())]
            lines.append(f"{indent}if 'save_dir_full' in locals() and os.path.isdir(save_dir_full):\n")
            lines.append(f"{indent}    shutil.rmtree(save_dir_full)\n")
        elif re.match(r"^(\s*)os\.remove\(crop_coord_save_path\)\s*$", line.rstrip("\n")):
            indent = line[: len(line) - len(line.lstrip())]
            lines.append(f"{indent}if os.path.exists(crop_coord_save_path):\n")
            lines.append(f"{indent}    os.remove(crop_coord_save_path)\n")
        else:
            lines.append(line)
    destination.write_text("".join(lines), encoding="utf-8")


def render_with_musetalk(portrait: Path, audio: Path, output_video: Path) -> None:
    root_value = settings.LIPSIC_MUSETALK_ROOT.strip()
    if not root_value:
        raise MuseTalkConfigurationError("LIPSIC_ENGINE_BACKEND=musetalk requires LIPSIC_MUSETALK_ROOT.")
    root = Path(root_value).expanduser().resolve()
    python = settings.LIPSIC_MUSETALK_PYTHON.strip() or "python"
    config_source = _resolve(root, settings.LIPSIC_MUSETALK_CONFIG)
    script = root / "scripts" / "inference.py"
    if not root.is_dir() or not script.is_file():
        raise MuseTalkConfigurationError(f"MuseTalk checkout or inference script not found: {root}")
    if not config_source.is_file():
        raise MuseTalkConfigurationError(f"MuseTalk config not found: {config_source}")
    if not portrait.is_file() or not audio.is_file():
        raise MuseTalkConfigurationError("MuseTalk input portrait and audio must be existing files.")
    missing = missing_model_files(root)
    if missing:
        names = ", ".join(str(path) for path in missing)
        raise MuseTalkConfigurationError(f"MuseTalk model files are missing or too small: {names}")
    if not shutil.which("ffmpeg"):
        raise MuseTalkConfigurationError("FFmpeg is required by MuseTalk and Lipsic assembly.")
    if settings.LIPSIC_MUSETALK_BATCH_SIZE < 1:
        raise MuseTalkConfigurationError("LIPSIC_MUSETALK_BATCH_SIZE must be at least 1.")

    output_video.parent.mkdir(parents=True, exist_ok=True)
    work = output_video.parent / "musetalk_work"
    work.mkdir(parents=True, exist_ok=True)
    runtime_config = work / "inference.yaml"
    result_dir = work / "results"
    result_dir.mkdir(parents=True, exist_ok=True)
    _write_config(config_source, runtime_config, portrait, audio, settings.LIPSIC_MUSETALK_TASK_ID)
    safe_script = work / "inference_safe.py"
    _safe_inference_script(script, safe_script)

    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    preflight = _checked(
        [python, "-c", "import torch; assert torch.cuda.is_available(), 'CUDA is unavailable'; free,total=torch.cuda.mem_get_info(); print(torch.cuda.get_device_name(0)); print(free); print(total)"],
        cwd=root, env=env, timeout=60,
    )
    rows = preflight.stdout.strip().splitlines()
    free_bytes = int(rows[-2])
    if free_bytes < int(settings.LIPSIC_MUSETALK_MIN_FREE_VRAM_GB * 1024**3):
        raise MuseTalkConfigurationError(
            f"MuseTalk preflight found only {free_bytes / 1024**3:.2f} GiB free VRAM; "
            f"minimum is {settings.LIPSIC_MUSETALK_MIN_FREE_VRAM_GB:.2f} GiB."
        )

    started_at = time.time()
    command = [
        python, str(safe_script),
        "--inference_config", str(runtime_config),
        "--result_dir", str(result_dir),
        "--unet_model_path", str(_resolve(root, settings.LIPSIC_MUSETALK_UNET)),
        "--unet_config", str(_resolve(root, settings.LIPSIC_MUSETALK_UNET_CONFIG)),
        "--whisper_dir", str(_resolve(root, settings.LIPSIC_MUSETALK_WHISPER_DIR)),
        "--vae_type", "sd-vae",
        "--fps", str(settings.LIPSIC_FPS),
        "--batch_size", str(settings.LIPSIC_MUSETALK_BATCH_SIZE),
        "--version", settings.LIPSIC_MUSETALK_VERSION,
        "--ffmpeg_path", shutil.which("ffmpeg") or "ffmpeg",
    ]
    if settings.LIPSIC_MUSETALK_FLOAT16:
        command.append("--use_float16")
    _checked(command, cwd=root, env=env, timeout=settings.LIPSIC_MUSETALK_TIMEOUT_SECONDS)
    generated = _find_mp4(result_dir, started_at) or _find_mp4(work, started_at)
    if not generated:
        raise RuntimeError(f"MuseTalk finished without a valid MP4 under {work}.")
    shutil.copy2(generated, output_video)
