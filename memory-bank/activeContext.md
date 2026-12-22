# Active Context

## Changes Made (2026-12-22)
- Migrated Melouz AI inference from CPU to CUDA on Ubuntu 24.04 / RTX 3050 Laptop (driver 580.196.07, CUDA 13.0).
- Installed `onnxruntime-gpu[cuda,cudnn]==1.32.0` into `.venv` via `uv`, which pulls CUDA 13 + cuDNN 9 runtime libraries into site-packages (no system driver or toolkit changes). `ort.preload_dlls(directory="")` loads them before CUDA session creation.
- Added `df_gpu.py`: DeepFilterNet3 ONNX (enc/erb_dec/df_dec from `models/DeepFilterNet3_onnx.tar.gz`) DSP + streaming pipeline matching upstream Rust `libDF` CLI defaults, running on `CUDAExecutionProvider`. Validated against `bin/deep-filter -D` output (correlation 1.00000, RMS diff ~2.5e-5 on all 4 demo clips); ~20x faster.
- Updated `server.py`: CUDA providers for Silero VAD, GPU DeepFilterNet engine with automatic CPU fallback, new health fields (`cuda_available`, `deep_filter_device`, `vad_device`).
- Updated `requirements.txt` and `README.md` for the CUDA setup using `uv`.

## Verification
- `/api/health`: `cuda_available: true`, `deep_filter_device: CUDAExecutionProvider`, `vad_device: CUDAExecutionProvider`.
- `/api/enhance` 10s upload: ~175 ms (RTF 0.0175) after warmup; GPU memory ~728 MiB.
- `/ws/live`: telemetry + 1s chunk denoise stats flowing with ~15-17 ms per chunk.

## Exact Next Step
- Run the app (`uv run --python .venv/bin/python -m uvicorn server:app --host 127.0.0.1 --port 8000`) and open http://127.0.0.1:8000 to use the GPU-accelerated live microphone / upload enhancement; check `/api/health` to confirm CUDA is active.
