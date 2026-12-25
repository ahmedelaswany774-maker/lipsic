# Phase 2 — MuseTalk 1.5 integration

## Implemented

- Added `LIPSIC_ENGINE_BACKEND=musetalk` to the engine selector.
- Added `lipsic/musetalk_adapter.py` for the official MuseTalk 1.5 inference module.
- Added environment-driven settings for the MuseTalk root, Python executable, inference config, timeout, batch size, and FP16.
- Added per-job YAML generation using the actual portrait and audio paths.
- Added CUDA preflight, required-weight checks, and non-empty MP4 verification.
- Added configuration and deployment documentation.

## Structural tests

The following checks were run after the changes:

```bash
python -m compileall lipsic
python -c "from lipsic.config import Settings; print(Settings(LIPSIC_ENGINE_BACKEND='musetalk').LIPSIC_ENGINE_BACKEND)"
```

Expected results: Python compilation succeeds and the backend setting resolves to `musetalk`.

## GPU inference status

No MuseTalk GPU inference was run in this repository session. The repository checkout does not include the MuseTalk model cache, and this sandbox does not provide the required NVIDIA CUDA runtime. Therefore Arabic lip-sync quality, VRAM usage, runtime, and production readiness remain unverified.

## First real render checklist

1. Provision an NVIDIA GPU worker with the pinned MuseTalk environment.
2. Clone MuseTalk and download all required weights to persistent storage.
3. Set the MuseTalk variables in `.env` and keep secrets out of Git.
4. Submit a five-to-ten-second portrait/audio sample with `batch_size=1` and FP16.
5. Inspect the resulting MP4 with `ffprobe` and review it visually and audibly before making any Arabic synchronization claim.
