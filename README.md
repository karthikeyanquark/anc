# Melouz

Melouz is a CPU-oriented audio enhancement demo. It provides a browser interface for comparing pre-generated noise scenarios, enhancing uploaded recordings, and monitoring live microphone audio. Audio enhancement uses the DeepFilterNet3 command-line program; live speech detection uses Silero VAD.

## Features

- Compare raw and enhanced samples for vehicle rumble, drone/rotor whine, wind/static, and impulse bursts.
- Enhance WAV, FLAC, or OGG uploads (up to 30 MB and 60 seconds).
- View audio level, speech activity, and impulse alerts from the live microphone.
- Adjust the DeepFilterNet attenuation limit and post-filter, and apply optional high-pass and notch pre-filters.
- Optionally monitor processed microphone audio through headphones.

## Requirements

- Python 3.10 or later.
- The runtime files below, which are not included in this repository:
  - `bin/deep-filter` — the DeepFilterNet CLI executable.
  - `models/DeepFilterNet3_onnx.tar.gz` — the DeepFilterNet3 model.
  - `models/silero_vad.onnx` — the Silero VAD ONNX model (optional; speech detection reports as unavailable without a working model).

The binary and models are ignored by Git. Obtain them from their respective upstream projects and place them at these paths before running audio enhancement. The application can start without the Silero VAD model, but enhancement requires both the DeepFilterNet executable and model.

## Setup and run

From the repository root, create a virtual environment and install the pinned Python dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

After adding the required runtime files, start the server:

```bash
python -m uvicorn server:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000> in a browser. Microphone access requires browser permission; use headphones before enabling processed audio monitoring to avoid feedback.

The health endpoint at <http://127.0.0.1:8000/api/health> reports whether the enhancement and VAD components are ready.

## Regenerate demo audio

`demo_assets/` already contains the sample recordings used by the interface. To regenerate them, the DeepFilterNet executable and model must be installed as above:

```bash
python prep_assets.py
```

By default, the script builds a synthetic speech-like placeholder. To mix in a clean voice recording instead:

```bash
python prep_assets.py --voice /path/to/voice.wav
```

Optional generation flags are `--atten-lim-db VALUE` (default `25`) and `--pf` (enable the DeepFilterNet post-filter).

## Notes

- Uploaded audio outputs are written to `uploads/`, which is intentionally excluded from Git.
- The server retains only a limited number of recent upload results.
- This is a local demo, not a hardened public-facing service.
