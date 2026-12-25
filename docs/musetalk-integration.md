# MuseTalk 1.5 integration

Lipsic supports MuseTalk as a selectable local GPU backend through `LIPSIC_ENGINE_BACKEND=musetalk`. The API process remains lightweight; the MuseTalk checkout and its CUDA/PyTorch environment are kept separate.

## Runtime configuration

```env
LIPSIC_ENGINE_BACKEND=musetalk
LIPSIC_MUSETALK_ROOT=/opt/MuseTalk
LIPSIC_MUSETALK_PYTHON=/opt/musetalk-venv/bin/python
LIPSIC_MUSETALK_INFERENCE_CONFIG=configs/inference/test.yaml
LIPSIC_MUSETALK_BATCH_SIZE=1
LIPSIC_MUSETALK_FLOAT16=true
LIPSIC_MUSETALK_TIMEOUT_SECONDS=21600
```

The adapter creates a per-job YAML with the real portrait and audio paths, runs a CUDA preflight, checks the required model files, invokes `python -m scripts.inference`, and only accepts a non-empty MP4 produced under the job result directory. It deliberately fails when CUDA is unavailable rather than silently running on CPU.

## MuseTalk checkout

Use the official repository and download its weights according to its upstream instructions. The adapter expects the inference script plus the MuseTalk 1.5 UNet, Whisper, SyncNet, DWPose, face-parsing, and SD-VAE assets. Keep those assets outside Git and on persistent storage.

## Validation gate

Structural tests and configuration checks do not prove GPU inference. A real validation run must record the GPU, CUDA/PyTorch versions, VRAM before/during/after inference, command exit status, runtime, MP4 streams, and a visual/audio review. Arabic lip-sync must remain `not reviewed` until an actual MuseTalk-produced clip is inspected.

## Low-cost deployment

Use a GPU worker that starts only for render jobs, keep the model cache on persistent storage, and stop the GPU host between batches. Do not expose the MuseTalk worker publicly; place it behind a private network and authenticate requests at the Lipsic API boundary.
