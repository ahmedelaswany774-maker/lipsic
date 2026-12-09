# Lipsic — Instinct Human Presenter Engine

Lipsic is a self-hostable, API-first presenter pipeline for turning a character portrait + finished voice track into a 720p MP4. The target is Arabic narration, Fish Audio, one reusable presenter identity, and a fixed studio background.

## Current implementation status

The repository contains the FastAPI job API, persistent job state, upload handling, FFmpeg assembly, a native Hallo2 long-inference adapter, and a MuseTalk 1.5 adapter intended for the first T4 benchmark. The MuseTalk adapter invokes an isolated upstream checkout, performs a CUDA/VRAM preflight, and rejects jobs that do not produce a real MP4.

**The model runtimes and weights are not bundled, and no GPU render has been run from this repository.** Arabic lip-sync is not yet validated. The first real test must use a 15–30 second Arabic Fish Audio sample before a 3–5 minute episode. See [PHASE_2_REPORT.md](PHASE_2_REPORT.md) and [notebooks/MuseTalk_Arabic_Colab.ipynb](notebooks/MuseTalk_Arabic_Colab.ipynb).

## Architecture

```
Instinct / client
      |
      v
 FastAPI  ---- SQLite job registry
      |
      v
 Background worker
      |
      +--> portrait + Fish Audio file
      |
      +--> MuseTalk 1.5 adapter (isolated CUDA/PyTorch environment)
      |
      +--> Hallo2 long-duration adapter (isolated CUDA/PyTorch environment)
      |
      +--> FFmpeg: normalize 720p + exact supplied audio
      |
      v
 MP4 result + job status
```

## Quick start (API)

1. Install Python 3.11+ and FFmpeg.
2. Create an environment and install dependencies:

   ```bash
   python -m venv .venv
   # Windows: .venv\\Scripts\\activate
   # Linux/macOS: source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. Start the API:

   ```bash
   uvicorn lipsic.main:app --host 0.0.0.0 --port 8000
   ```

4. Open `http://localhost:8000/docs`.

## Enable Hallo2

Install the official Hallo2 checkout and pretrained weights in a separate CUDA environment, then set:

```env
LIPSIC_ENGINE_BACKEND=hallo2
LIPSIC_HALLO2_ROOT=/absolute/path/to/hallo2
LIPSIC_HALLO2_PYTHON=/absolute/path/to/hallo2-python
LIPSIC_HALLO2_CONFIG=configs/inference/long.yaml
```

See [docs/hallo2-integration.md](docs/hallo2-integration.md) for exact constraints and validation gates. The current GPU hosting decision and first-run checklist are in [docs/gpu-runtime-plan.md](docs/gpu-runtime-plan.md). The project now also includes a separately deployable TA2.0 GPU worker and remote API adapter; see [docs/gpu-worker-deployment.md](docs/gpu-worker-deployment.md). TA2.0 is the current short-sample research candidate; it is not yet integrated or verified with Arabic audio. Alternatively, set `LIPSIC_ENGINE_BACKEND=command` and provide a custom `LIPSIC_ENGINE_COMMAND`.

## API

- `GET /health` — service health
- `POST /v1/jobs` — create a job (multipart: `portrait`, `audio`, optional `script`)
- `GET /v1/jobs/{job_id}` — status and progress
- `GET /v1/jobs/{job_id}/result` — download completed MP4
- `GET /v1/characters` — list registered character profiles
- `POST /v1/characters` — register a reusable portrait profile

See [docs/api.md](docs/api.md).

## Defaults and deployment

- Final output: 1280x720, 25 fps, H.264/AAC, MP4
- Audio: exact uploaded Fish Audio track is re-muxed after animation
- Job state: SQLite locally; use managed DB/object storage for multi-instance deployment
- Worker: in-process background task for the first version; use a durable queue for production
- GPU hosting: provider-dependent; free GPU quotas are not guaranteed or unlimited
- The current Hallo2 output is opaque/full-frame. A separate fixed studio background still needs a validated foreground-matting stage.

## Security

- Keep the API private behind authentication before exposing it to agents or the public internet.
- Do not commit voice files, portraits, model weights, API keys, or generated videos.
- Apply upload limits and retention policies in production.
