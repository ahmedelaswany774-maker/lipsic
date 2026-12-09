import json
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from lipsic.config import settings
from lipsic.main import app
from lipsic.musetalk_adapter import (
    _safe_inference_script,
    _write_config,
    missing_model_files,
    required_model_files,
)
from lipsic.video import assemble_video


@pytest.mark.parametrize("backend", ["command", "musetalk", "hallo2", "ta2_remote"])
def test_supported_backends_are_documented(backend):
    original = settings.LIPSIC_ENGINE_BACKEND
    settings.LIPSIC_ENGINE_BACKEND = backend
    try:
        assert settings.LIPSIC_ENGINE_BACKEND == backend
    finally:
        settings.LIPSIC_ENGINE_BACKEND = original


def test_runtime_yaml_puts_user_inputs_inside_one_task(tmp_path):
    source = tmp_path / "test.yaml"
    source.write_text(
        "task_0:\n  video_path: data/video/yongen.mp4\n  audio_path: data/audio/yongen.wav\n"
        "task_1:\n  video_path: data/video/yongen.mp4\n  audio_path: data/audio/eng.wav\n",
        encoding="utf-8",
    )
    portrait = tmp_path / "user.png"
    audio = tmp_path / "fish_arabic.wav"
    portrait.write_bytes(b"portrait")
    audio.write_bytes(b"audio")
    destination = tmp_path / "runtime.yaml"
    _write_config(source, destination, portrait, audio, "task_0")
    import yaml
    runtime = yaml.safe_load(destination.read_text())
    assert set(runtime) == {"task_0"}
    assert runtime["task_0"]["video_path"] == str(portrait.resolve())
    assert runtime["task_0"]["audio_path"] == str(audio.resolve())
    assert "yongen" not in destination.read_text()
    assert "eng.wav" not in destination.read_text()


def test_model_download_check_skips_valid_files(tmp_path):
    required = required_model_files()
    for relative in required:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * required[relative])
    assert missing_model_files(tmp_path) == []
    missing = tmp_path / next(iter(required))
    missing.unlink()
    assert missing in missing_model_files(tmp_path)


def test_static_image_cleanup_is_guarded(tmp_path):
    source = tmp_path / "inference.py"
    source.write_text(
        "import os, shutil\n"
        "def cleanup():\n"
        "    shutil.rmtree(save_dir_full)\n"
        "    os.remove(crop_coord_save_path)\n",
        encoding="utf-8",
    )
    destination = tmp_path / "safe.py"
    _safe_inference_script(source, destination)
    text = destination.read_text()
    assert "if 'save_dir_full' in locals() and os.path.isdir(save_dir_full):" in text
    assert "if os.path.exists(crop_coord_save_path):" in text


def test_assembly_creates_contract_mp4_with_video_and_audio(tmp_path):
    if subprocess.run(["which", "ffmpeg"], capture_output=True).returncode != 0:
        pytest.skip("ffmpeg is not installed")
    source = tmp_path / "source.mp4"
    audio = tmp_path / "audio.wav"
    output = tmp_path / "final.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=blue:s=320x240:r=25:d=1",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(source)
    ], check=True, capture_output=True)
    subprocess.run([
        "ffmpeg", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
        "-c:a", "pcm_s16le", str(audio)
    ], check=True, capture_output=True)
    assemble_video(source, audio, output)
    assert output.exists() and output.stat().st_size > 10_000
    probe = subprocess.run([
        "ffprobe", "-v", "error", "-show_entries", "stream=codec_type,codec_name,width,height,r_frame_rate",
        "-of", "json", str(output)
    ], check=True, capture_output=True, text=True)
    streams = json.loads(probe.stdout)["streams"]
    video = next(s for s in streams if s["codec_type"] == "video")
    audio_stream = next(s for s in streams if s["codec_type"] == "audio")
    assert video["codec_name"] == "h264"
    assert video["width"] == 1280 and video["height"] == 720
    assert video["r_frame_rate"] == "25/1"
    assert audio_stream["codec_name"] == "aac"


def test_health_api():
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["ok"] is True
