# Audit-fix report for MuseTalk T4 branch

## Scope

This commit is an incremental fix on top of `2d9966c`. It does not replace the project and does not claim a successful MuseTalk render.

## Fixes applied

The runtime YAML now contains exactly one task mapping. The selected task contains the absolute user portrait and Fish Audio paths under `video_path` and `audio_path`. The example `yongen` and `eng.wav` paths are not passed to MuseTalk.

The Colab notebook persists the selected input names in `Drive/MyDrive/Lipsic/input/selection.json`. When that file remains valid, later runs reuse the same files and do not request another upload. If multiple saved files exist, the notebook prints the candidates and asks only for a filename selection.

Model acquisition now checks every required file and a minimum size before downloading. The notebook downloads only missing or undersized files into the Drive-backed model directories. It never removes the Drive `models` directory. MuseTalk's `./models` path is created as a symlink to that Drive directory only when no conflicting directory exists.

The adapter checks CUDA and free VRAM before model loading. `LIPSIC_MUSETALK_BATCH_SIZE` is configurable and defaults to `1`. The adapter does not infer T4 compatibility from this setting. A real T4 run is required before making that claim.

MuseTalk's upstream static-image path has an unconditional cleanup reference to `save_dir_full`, which is not created for an image input. The adapter and Notebook execute a per-run patched copy that guards that cleanup and the coordinate-file removal. No user input or model directory is inside the temporary result directory.

## Tests

Nine local tests passed. They cover the supported backend list, task-scoped YAML input paths, model-file presence/size checks, static-image cleanup guards, an HTTP `/health` response, and FFmpeg assembly with both H.264 video and AAC audio at 1280x720 and 25 fps.

The patched copy of the current upstream `scripts/inference.py` also passed Python syntax compilation. The Notebook JSON passed parsing and `git diff --check` passed.

These are structural and media-assembly tests. They do not load MuseTalk weights, run a neural inference, measure peak T4 VRAM, validate Arabic phoneme alignment, or prove identity consistency. No MuseTalk-generated MP4 exists from this environment.

## GPU status

The current sandbox has no usable CUDA runtime or `nvidia-smi`, so no GPU test was performed. T4 compatibility, Arabic quality, and 3–5 minute stability remain unverified until the Drive Notebook is run in an authorized CUDA session with the actual portrait and Fish Audio file.
