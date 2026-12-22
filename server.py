import asyncio
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from scipy.signal import butter, iirnotch, resample_poly, sosfilt, tf2sos

from df_gpu import DeepFilterGPU


def _ort_providers() -> list[str]:
    if "CUDAExecutionProvider" in ort.get_available_providers():
        try:
            ort.preload_dlls(directory="")
        except Exception:
            pass
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


ORT_PROVIDERS = _ort_providers()
CUDA_AVAILABLE = "CUDAExecutionProvider" in ORT_PROVIDERS

BASE_DIR = Path(__file__).resolve().parent
BIN_PATH = BASE_DIR / "bin" / "deep-filter"
MODEL_PATH = BASE_DIR / "models" / "DeepFilterNet3_onnx.tar.gz"
VAD_MODEL_PATH = BASE_DIR / "models" / "silero_vad.onnx"
DEMO_DIR = BASE_DIR / "demo_assets"
INDEX_PATH = BASE_DIR / "index.html"
UPLOAD_DIR = BASE_DIR / "uploads"

def _resolve_deep_filter_cmd() -> tuple[list[str] | None, str | None]:
    if BIN_PATH.exists():
        return [str(BIN_PATH)], None
    for name in ("deepFilter", "deep-filter-py", "deep-filter"):
        exe = shutil.which(name)
        if exe:
            return [exe], None
    return None, f"Missing binary: {BIN_PATH} (or install DeepFilterNet / add deepFilter to PATH)"

TARGET_SR = 48000
VAD_SR = 16000
VAD_FRAME = 512
VAD_CONTEXT = 64
MAX_UPLOAD_BYTES = 30 * 1024 * 1024
MAX_STORED_UPLOADS = 20
UUID_WAV_RE = re.compile(r"^[0-9a-f]{32}_(raw|enhanced)\.wav$")

DEMO_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def db(val: float) -> float:
    return round(20.0 * math.log10(max(float(val), 1e-12)), 2)


def rms(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def peak(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    return float(np.max(np.abs(x)))


def resample_mono(x: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    src_sr = int(round(src_sr))
    dst_sr = int(round(dst_sr))
    x = np.asarray(x, dtype=np.float32)
    if x.size == 0 or src_sr == dst_sr:
        return x
    g = math.gcd(src_sr, dst_sr)
    return resample_poly(x, dst_sr // g, src_sr // g).astype(np.float32)


def build_prefilter_sos(sr: int, highpass_hz: float, notch_hz: float) -> np.ndarray | None:
    sections = []
    nyq = 0.5 * sr
    if highpass_hz and 20.0 <= highpass_hz < nyq * 0.9:
        sections.append(butter(2, highpass_hz, btype="highpass", fs=sr, output="sos"))
    if notch_hz and 20.0 <= notch_hz < nyq * 0.9:
        b, a = iirnotch(notch_hz, Q=30.0, fs=sr)
        sections.append(tf2sos(b, a))
    if not sections:
        return None
    return np.vstack(sections)


def apply_prefilter_once(x: np.ndarray, sr: int, highpass_hz: float, notch_hz: float) -> np.ndarray:
    sos = build_prefilter_sos(sr, highpass_hz, notch_hz)
    if sos is None or x.size == 0:
        return x.astype(np.float32, copy=False)
    return sosfilt(sos, x).astype(np.float32)


class SileroVAD:
    def __init__(self, model_path: Path) -> None:
        self.ready = False
        self.error: str | None = None
        self.mode = "unavailable"
        self.input_info: list[tuple[str, Any, str]] = []
        self.session: ort.InferenceSession | None = None
        self.device = "cpu"
        self.sr_is_1d = False
        self.fixed_len: int | None = None
        self.state_shape = (2, 1, 128)
        self.hc_shape = (2, 1, 64)

        if not model_path.exists():
            self.error = f"Missing {model_path.name}"
            return
        try:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            sess = ort.InferenceSession(
                str(model_path), sess_options=opts, providers=ORT_PROVIDERS
            )
            self.device = sess.get_providers()[0]
            inputs = {inp.name: inp for inp in sess.get_inputs()}
            self.input_info = [(i.name, i.shape, i.type) for i in sess.get_inputs()]

            if "sr" in inputs and isinstance(inputs["sr"].shape, (list, tuple)):
                self.sr_is_1d = len(inputs["sr"].shape) == 1

            in_shape = inputs["input"].shape if "input" in inputs else []
            if len(in_shape) == 2 and isinstance(in_shape[1], int):
                self.fixed_len = in_shape[1]

            if "state" in inputs:
                self.mode = "v5/v6"
                st_shape = inputs["state"].shape
                self.state_shape = tuple(
                    int(d) if isinstance(d, int) and d > 0 else default
                    for d, default in zip(st_shape, (2, 1, 128))
                )
            elif {"h", "c"}.issubset(inputs):
                self.mode = "v4"
                h_shape = inputs["h"].shape
                self.hc_shape = tuple(
                    int(d) if isinstance(d, int) and d > 0 else default
                    for d, default in zip(h_shape, (2, 1, 64))
                )
            else:
                self.error = f"Unrecognized Silero VAD inputs: {list(inputs.keys())}"
                return

            self.session = sess
            self.ready = True
        except Exception as exc:
            self.error = str(exc)

    def new_state(self) -> dict[str, Any]:
        st: dict[str, Any] = {
            "buf": np.zeros(0, dtype=np.float32),
            "context": np.zeros(VAD_CONTEXT, dtype=np.float32),
            "last_prob": 0.0,
        }
        if self.mode == "v5/v6":
            st["state"] = np.zeros(self.state_shape, dtype=np.float32)
        elif self.mode == "v4":
            st["h"] = np.zeros(self.hc_shape, dtype=np.float32)
            st["c"] = np.zeros(self.hc_shape, dtype=np.float32)
        return st

    def _run_frame(self, frame_512: np.ndarray, st: dict[str, Any]) -> float:
        assert self.session is not None
        sr_val = (
            np.array([VAD_SR], dtype=np.int64)
            if self.sr_is_1d
            else np.array(VAD_SR, dtype=np.int64)
        )
        if self.mode == "v5/v6":
            if self.fixed_len == VAD_FRAME:
                x = frame_512[None, :].astype(np.float32)
            else:
                x = np.concatenate([st["context"], frame_512], axis=0)[None, :].astype(np.float32)
            st["context"] = frame_512[-VAD_CONTEXT:].copy()
            outs = self.session.run(None, {"input": x, "state": st["state"], "sr": sr_val})
            st["state"] = outs[1]
            return float(np.asarray(outs[0]).reshape(-1)[0])
        else:
            x = frame_512[None, :].astype(np.float32)
            outs = self.session.run(
                None, {"input": x, "h": st["h"], "c": st["c"], "sr": sr_val}
            )
            st["h"], st["c"] = outs[1], outs[2]
            return float(np.asarray(outs[0]).reshape(-1)[0])

    def process(self, audio_16k: np.ndarray, st: dict[str, Any]) -> float:
        if not self.ready or self.session is None or audio_16k.size == 0:
            return float(st.get("last_prob", 0.0))
        combined = np.concatenate([st["buf"], audio_16k.astype(np.float32, copy=False)], axis=0)
        offset = 0
        last_prob = float(st["last_prob"])
        while offset + VAD_FRAME <= combined.size:
            frame = combined[offset : offset + VAD_FRAME]
            last_prob = self._run_frame(frame, st)
            offset += VAD_FRAME
        st["buf"] = combined[offset:].copy()
        st["last_prob"] = last_prob
        return last_prob

    def speech_ratio(self, audio_16k: np.ndarray, threshold: float = 0.5) -> float:
        if not self.ready or audio_16k.size < VAD_FRAME:
            return 0.0
        st = self.new_state()
        hits = 0
        total = 0
        for offset in range(0, audio_16k.size - VAD_FRAME + 1, VAD_FRAME):
            p = self._run_frame(audio_16k[offset : offset + VAD_FRAME], st)
            total += 1
            if p >= threshold:
                hits += 1
        return round((hits / max(total, 1)) * 100.0, 1)


def run_deep_filter_array(
    audio_48k: np.ndarray, atten_lim_db: float, post_filter: bool
) -> tuple[np.ndarray, float, float]:
    """Run DeepFilterNet3 on a 48 kHz mono float32 array (CUDA ONNX, else CPU CLI)."""
    if df_gpu_engine is not None:
        t0 = time.perf_counter()
        enh_mono = df_gpu_engine.process(audio_48k, atten_lim_db, post_filter)
        elapsed_s = time.perf_counter() - t0
        dur_s = max(audio_48k.size / TARGET_SR, 1e-3)
        return enh_mono, elapsed_s / dur_s, elapsed_s * 1000.0

    cmd_base, err = _resolve_deep_filter_cmd()
    if not cmd_base:
        raise FileNotFoundError(err or "DeepFilterNet binary not found")

    atten_lim_db = float(np.clip(atten_lim_db, 0.0, 100.0))
    audio_safe = np.clip(audio_48k, -0.98, 0.98).astype(np.float32)
    dur_s = max(audio_safe.size / TARGET_SR, 1e-3)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        in_wav = tmp_dir / "in.wav"
        out_dir = tmp_dir / "out"
        out_dir.mkdir()
        sf.write(str(in_wav), audio_safe, TARGET_SR, subtype="PCM_16")

        cmd = list(cmd_base)
        # Rust deep-filter CLI expects an explicit model tar.gz; Python deepFilter uses model name/cache.
        if BIN_PATH.exists() and MODEL_PATH.exists():
            cmd += ["-D", "-m", str(MODEL_PATH)]
        else:
            cmd += ["-m", "DeepFilterNet3"]
        cmd += ["-a", str(int(round(atten_lim_db))), "-o", str(out_dir)]
        if post_filter:
            cmd.append("--pf")
        cmd.append(str(in_wav))

        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        elapsed_s = time.perf_counter() - t0
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(f"deep-filter failed: {detail[-1200:]}")

        candidates = [out_dir / "in.wav", *sorted(out_dir.glob("*.wav"))]
        out_wav = next((p for p in candidates if p.exists()), None)
        if out_wav is None:
            raise FileNotFoundError("deep-filter did not produce output WAV.")
        enh, enh_sr = sf.read(str(out_wav), dtype="float32", always_2d=True)
        enh_mono = enh.mean(axis=1)
        if enh_sr != TARGET_SR:
            enh_mono = resample_mono(enh_mono, enh_sr, TARGET_SR)
        enh_mono = np.clip(enh_mono, -0.98, 0.98).astype(np.float32)
        return enh_mono, elapsed_s / dur_s, elapsed_s * 1000.0


def prune_uploads() -> None:
    files = sorted(UPLOAD_DIR.glob("*.wav"), key=lambda p: p.stat().st_mtime, reverse=True)
    for stale in files[MAX_STORED_UPLOADS * 2 :]:
        stale.unlink(missing_ok=True)


df_gpu_engine: DeepFilterGPU | None = None
if MODEL_PATH.exists():
    try:
        df_gpu_engine = DeepFilterGPU(MODEL_PATH, providers=ORT_PROVIDERS)
    except Exception as exc:
        print(f"DeepFilterNet GPU init failed, using CPU CLI fallback: {exc}", flush=True)

vad_engine = SileroVAD(VAD_MODEL_PATH)
app = FastAPI(title="Melouz Audio Engine")
app.mount("/demo_assets", StaticFiles(directory=str(DEMO_DIR)), name="demo_assets")


@app.get("/")
def serve_index() -> FileResponse:
    if not INDEX_PATH.exists():
        raise HTTPException(status_code=404, detail="index.html not found")
    return FileResponse(str(INDEX_PATH), media_type="text/html")


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "brand": "Melouz",
        "deep_filter_ready": BIN_PATH.exists() or shutil.which("deepFilter") is not None or shutil.which("deep-filter-py") is not None,
        "model_ready": MODEL_PATH.exists() or shutil.which("deepFilter") is not None or shutil.which("deep-filter-py") is not None,
        "vad_ready": vad_engine.ready,
        "vad_mode": vad_engine.mode,
        "vad_error": vad_engine.error,
        "vad_inputs": vad_engine.input_info,
        "cuda_available": CUDA_AVAILABLE,
        "deep_filter_device": df_gpu_engine.device if df_gpu_engine else "cpu (cli)",
        "vad_device": vad_engine.device,
    }


@app.get("/api/scenarios")
def get_scenarios() -> dict[str, Any]:
    manifest_path = DEMO_DIR / "manifest.json"
    if not manifest_path.exists():
        raise HTTPException(status_code=404, detail="demo_assets/manifest.json missing")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


@app.get("/api/uploads/{filename}")
def get_upload(filename: str) -> FileResponse:
    if not UUID_WAV_RE.match(filename):
        raise HTTPException(status_code=400, detail="Invalid filename")
    path = (UPLOAD_DIR / filename).resolve()
    if path.parent != UPLOAD_DIR.resolve() or not path.exists():
        raise HTTPException(status_code=404, detail="Upload not found")
    return FileResponse(str(path), media_type="audio/wav")


@app.post("/api/enhance")
async def enhance_upload(
    file: UploadFile = File(...),
    atten_lim_db: float = Form(25.0),
    post_filter: bool = Form(False),
    highpass_hz: float = Form(0.0),
    notch_hz: float = Form(0.0),
) -> dict[str, Any]:
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty audio upload")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds 30 MB limit")

    suffix = Path(file.filename or "upload.wav").suffix.lower() or ".wav"
    if suffix not in {".wav", ".flac", ".ogg"}:
        suffix = ".wav"
    tmp_in = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    try:
        try:
            tmp_in.write(data)
            tmp_in.close()
            audio, src_sr = sf.read(tmp_in.name, dtype="float32", always_2d=True)
        except Exception as exc:
            raise HTTPException(
                status_code=400, detail=f"Could not decode audio (use WAV/FLAC/OGG): {exc}"
            )
    finally:
        try:
            os.unlink(tmp_in.name)
        except FileNotFoundError:
            pass

    mono = audio.mean(axis=1)
    if mono.size == 0:
        raise HTTPException(status_code=400, detail="Audio contains no samples")
    max_samples = src_sr * 60
    if mono.size > max_samples:
        mono = mono[:max_samples]

    audio_48k = resample_mono(mono, src_sr, TARGET_SR)
    if highpass_hz > 0 or notch_hz > 0:
        audio_48k = apply_prefilter_once(audio_48k, TARGET_SR, highpass_hz, notch_hz)

    pk = peak(audio_48k)
    if pk > 0.95:
        audio_48k = audio_48k * (0.95 / pk)

    try:
        enh_48k, rtf, proc_ms = await asyncio.to_thread(
            run_deep_filter_array, audio_48k, atten_lim_db, post_filter
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    audio_16k = resample_mono(audio_48k, TARGET_SR, VAD_SR)
    speech_pct = vad_engine.speech_ratio(audio_16k)

    uid = uuid.uuid4().hex
    raw_name = f"{uid}_raw.wav"
    enh_name = f"{uid}_enhanced.wav"
    sf.write(str(UPLOAD_DIR / raw_name), np.clip(audio_48k, -0.98, 0.98), TARGET_SR, subtype="PCM_16")
    sf.write(str(UPLOAD_DIR / enh_name), enh_48k, TARGET_SR, subtype="PCM_16")
    prune_uploads()

    rms_raw_db = db(rms(audio_48k))
    rms_enh_db = db(rms(enh_48k))
    return {
        "label": (file.filename or "Uploaded clip")[:64],
        "raw_url": f"/api/uploads/{raw_name}",
        "enhanced_url": f"/api/uploads/{enh_name}",
        "duration_s": round(min(audio_48k.size, enh_48k.size) / TARGET_SR, 2),
        "sample_rate": TARGET_SR,
        "peak_db_before": db(peak(audio_48k)),
        "peak_db_after": db(peak(enh_48k)),
        "rms_db_before": rms_raw_db,
        "rms_db_after": rms_enh_db,
        "reduction_db": round(rms_raw_db - rms_enh_db, 2),
        "atten_lim_db": float(atten_lim_db),
        "post_filter": bool(post_filter),
        "vad_speech_pct": speech_pct,
        "rtf": round(rtf, 4),
        "processing_ms": round(proc_ms, 1),
    }


@app.websocket("/ws/live")
async def ws_live(ws: WebSocket) -> None:
    await ws.accept()
    cfg: dict[str, Any] = {
        "sample_rate": 48000,
        "atten_lim_db": 25.0,
        "post_filter": False,
        "highpass_hz": 0.0,
        "notch_hz": 0.0,
        "denoise_enabled": True,
        "monitor_enabled": False,
        "gate_threshold_db": -6.0,
    }
    vad_state = vad_engine.new_state()
    sos_key: tuple[int, float, float] | None = None
    sos_mat: np.ndarray | None = None
    sos_zi: np.ndarray | None = None

    chunk_samples_48k = TARGET_SR
    monitor_buf = np.zeros(0, dtype=np.float32)
    denoise_task: asyncio.Task[None] | None = None

    async def process_monitor_chunk(buf_48k: np.ndarray, src_sr: int, atten: float, pf: bool) -> None:
        try:
            enh_48k, rtf, proc_ms = await asyncio.to_thread(
                run_deep_filter_array, buf_48k, atten, pf
            )
            rms_b = db(rms(buf_48k))
            rms_a = db(rms(enh_48k))
            await ws.send_json(
                {
                    "type": "chunk_stats",
                    "rtf": round(rtf, 3),
                    "processing_ms": round(proc_ms, 1),
                    "rms_before": rms_b,
                    "rms_after": rms_a,
                    "reduction_db": round(rms_b - rms_a, 2),
                }
            )
            if cfg["monitor_enabled"] and cfg["denoise_enabled"]:
                out_chunk = resample_mono(enh_48k, TARGET_SR, src_sr).astype(np.float32)
                fade = min(240, out_chunk.size // 4)
                if fade > 0:
                    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
                    out_chunk[:fade] *= ramp
                    out_chunk[-fade:] *= ramp[::-1]
                await ws.send_bytes(out_chunk.tobytes())
        except Exception:
            pass

    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break

            if msg.get("text") is not None:
                try:
                    payload = json.loads(msg["text"])
                except json.JSONDecodeError:
                    continue
                if payload.get("type") == "config":
                    for k in (
                        "sample_rate",
                        "atten_lim_db",
                        "post_filter",
                        "highpass_hz",
                        "notch_hz",
                        "denoise_enabled",
                        "monitor_enabled",
                        "gate_threshold_db",
                    ):
                        if k in payload:
                            cfg[k] = payload[k]
                elif payload.get("type") == "reset":
                    vad_state = vad_engine.new_state()
                    sos_key = None
                    monitor_buf = np.zeros(0, dtype=np.float32)
                continue

            raw_bytes = msg.get("bytes")
            if not raw_bytes or len(raw_bytes) < 4:
                continue

            src_sr = max(8000, int(round(float(cfg.get("sample_rate", 48000)))))
            samples = np.frombuffer(raw_bytes, dtype=np.float32).copy()
            if samples.size == 0:
                continue

            hp = float(cfg.get("highpass_hz", 0.0) or 0.0)
            nt = float(cfg.get("notch_hz", 0.0) or 0.0)
            new_key = (src_sr, hp, nt)
            if new_key != sos_key:
                sos_key = new_key
                sos_mat = build_prefilter_sos(src_sr, hp, nt)
                sos_zi = (
                    np.zeros((sos_mat.shape[0], 2), dtype=np.float64)
                    if sos_mat is not None
                    else None
                )
            if sos_mat is not None and sos_zi is not None:
                filtered, sos_zi = sosfilt(sos_mat, samples, zi=sos_zi)
                samples = filtered.astype(np.float32)

            rms_db = db(rms(samples))
            peak_db = db(peak(samples))
            gate_thresh = float(cfg.get("gate_threshold_db", -6.0))
            impulse_alert = peak_db >= gate_thresh

            chunk_16k = resample_mono(samples, src_sr, VAD_SR)
            vad_prob = vad_engine.process(chunk_16k, vad_state)

            await ws.send_json(
                {
                    "type": "telemetry",
                    "vad_prob": round(vad_prob, 3),
                    "rms_db": rms_db,
                    "peak_db": peak_db,
                    "impulse_alert": impulse_alert,
                    "sample_rate": src_sr,
                }
            )

            if cfg.get("denoise_enabled", True):
                chunk_48k = resample_mono(samples, src_sr, TARGET_SR)
                monitor_buf = np.concatenate([monitor_buf, chunk_48k], axis=0)
                if monitor_buf.size > chunk_samples_48k * 2:
                    monitor_buf = monitor_buf[-chunk_samples_48k:]
                if monitor_buf.size >= chunk_samples_48k:
                    if denoise_task is None or denoise_task.done():
                        segment = monitor_buf[:chunk_samples_48k].copy()
                        monitor_buf = monitor_buf[chunk_samples_48k:]
                        denoise_task = asyncio.create_task(
                            process_monitor_chunk(
                                segment,
                                src_sr,
                                float(cfg.get("atten_lim_db", 25.0)),
                                bool(cfg.get("post_filter", False)),
                            )
                        )
    except WebSocketDisconnect:
        pass
    finally:
        if denoise_task and not denoise_task.done():
            denoise_task.cancel()