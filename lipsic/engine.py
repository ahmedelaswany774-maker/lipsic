"""Select and invoke the configured portrait-animation backend."""
import os
import shlex
import subprocess
from pathlib import Path

from .config import settings


class EngineNotConfigured(RuntimeError):
    pass


def render_presenter(portrait: Path, audio: Path, output_video: Path) -> None:
    backend = settings.LIPSIC_ENGINE_BACKEND.strip().lower()
    if backend == "ta2_remote":
        from .ta2_remote_adapter import render_with_remote_ta2
        render_with_remote_ta2(portrait, audio, output_video)
        return
    if backend == "hallo2":
        from .hallo2_adapter import render_with_hallo2
        render_with_hallo2(portrait, audio, output_video)
        return
    if backend == "musetalk":
        from .musetalk_adapter import render_with_musetalk
        render_with_musetalk(portrait, audio, output_video)
        return

    if backend not in {"", "command"}:
        raise EngineNotConfigured(
            f"Unsupported LIPSIC_ENGINE_BACKEND={backend!r}. Supported: command, musetalk, hallo2, ta2_remote."
        )

    command = settings.LIPSIC_ENGINE_COMMAND.strip()
    if not command:
        raise EngineNotConfigured(
            "No animation backend configured. Set LIPSIC_ENGINE_BACKEND=hallo2 and "
            "LIPSIC_HALLO2_ROOT, or configure LIPSIC_ENGINE_COMMAND."
        )

    args = shlex.split(command, posix=os.name != "nt")
    args += [
        "--portrait", str(portrait.resolve()),
        "--audio", str(audio.resolve()),
        "--output", str(output_video.resolve()),
        "--width", str(settings.LIPSIC_OUTPUT_WIDTH),
        "--height", str(settings.LIPSIC_OUTPUT_HEIGHT),
        "--fps", str(settings.LIPSIC_FPS),
    ]
    completed = subprocess.run(args, capture_output=True, text=True, timeout=60 * 60)
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout)[-4000:]
        raise RuntimeError(f"Animation backend failed ({completed.returncode}): {detail}")
    if not output_video.exists() or output_video.stat().st_size < 10_000:
        raise RuntimeError("Animation backend returned without a valid video file.")
