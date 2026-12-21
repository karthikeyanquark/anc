import argparse
import json
import math
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfilt

SR = 48000
DURATION_S = 10.0
N_SAMPLES = int(SR * DURATION_S)

BASE_DIR = Path(__file__).resolve().parent
BIN_PATH = BASE_DIR / "bin" / "deep-filter"
MODEL_PATH = BASE_DIR / "models" / "DeepFilterNet3_onnx.tar.gz"
OUT_DIR = BASE_DIR / "demo_assets"


def db(val: float) -> float:
    return round(20.0 * math.log10(max(val, 1e-12)), 2)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def peak(x: np.ndarray) -> float:
    return float(np.max(np.abs(x)))


def bandpass(x: np.ndarray, low: float, high: float, order: int = 4) -> np.ndarray:
    sos = butter(order, [low, high], btype="bandpass", fs=SR, output="sos")
    return sosfilt(sos, x).astype(np.float32)


def lowpass(x: np.ndarray, cutoff: float, order: int = 4) -> np.ndarray:
    sos = butter(order, cutoff, btype="lowpass", fs=SR, output="sos")
    return sosfilt(sos, x).astype(np.float32)


def highpass(x: np.ndarray, cutoff: float, order: int = 4) -> np.ndarray:
    sos = butter(order, cutoff, btype="highpass", fs=SR, output="sos")
    return sosfilt(sos, x).astype(np.float32)


def load_or_make_voice(voice_path: str | None) -> tuple[np.ndarray, str]:
    if voice_path:
        p = Path(voice_path).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"Voice file not found: {p}")
        data, src_sr = sf.read(str(p), dtype="float32", always_2d=True)
        mono = data.mean(axis=1)
        if mono.size == 0:
            raise ValueError(f"Voice file is empty: {p}")
        if src_sr != SR:
            g = math.gcd(src_sr, SR)
            mono = resample_poly(mono, SR // g, src_sr // g).astype(np.float32)
        if mono.size < N_SAMPLES:
            reps = math.ceil(N_SAMPLES / mono.size)
            mono = np.tile(mono, reps)[:N_SAMPLES]
        else:
            mono = mono[:N_SAMPLES]
        mono = mono - float(np.mean(mono))
        return mono.astype(np.float32), p.name

    # Speech-like harmonic placeholder (replace with --voice my_voice.wav for investor demos)
    t = np.arange(N_SAMPLES, dtype=np.float64) / SR
    f0 = 132.0 + 18.0 * np.sin(2 * np.pi * 0.65 * t) + 7.0 * np.sin(2 * np.pi * 2.1 * t)
    phase = 2 * np.pi * np.cumsum(f0) / SR
    glottal = np.zeros_like(t)
    for k in range(1, 18):
        glottal += (1.0 / k) * np.sin(k * phase)
    formant1 = bandpass(glottal.astype(np.float32), 380.0, 950.0, order=3)
    formant2 = bandpass(glottal.astype(np.float32), 1100.0, 2600.0, order=3)
    voiced = 0.65 * formant1 + 0.35 * formant2
    # Syllable cadence with natural short pauses
    syllables = np.clip(np.sin(2 * np.pi * 3.4 * t) + 0.25, 0.0, 1.0) ** 1.4
    phrases = np.clip(np.sin(2 * np.pi * 0.38 * t + 0.4) + 0.35, 0.0, 1.0)
    env = (syllables * phrases).astype(np.float32)
    voice = voiced * env
    voice = voice - float(np.mean(voice))
    return voice.astype(np.float32), "synthetic_placeholder"


def make_vehicle_rumble(rng: np.random.Generator) -> np.ndarray:
    t = np.arange(N_SAMPLES, dtype=np.float64) / SR
    rpm_mod = 42.0 + 6.0 * np.sin(2 * np.pi * 0.22 * t)
    ph = 2 * np.pi * np.cumsum(rpm_mod) / SR
    engine = (
        0.55 * np.sin(ph)
        + 0.35 * np.sin(2 * ph)
        + 0.20 * np.sin(3 * ph)
        + 0.12 * np.sin(4 * ph)
    ).astype(np.float32)
    cabin = lowpass(rng.standard_normal(N_SAMPLES).astype(np.float32), 280.0)
    return engine + 1.8 * cabin


def make_drone_whine(rng: np.random.Generator) -> np.ndarray:
    t = np.arange(N_SAMPLES, dtype=np.float64) / SR
    f = 280.0 + 130.0 * np.sin(2 * np.pi * 0.28 * t) + 35.0 * np.sin(2 * np.pi * 1.1 * t)
    ph = 2 * np.pi * np.cumsum(f) / SR
    tones = (
        0.60 * np.sin(ph)
        + 0.35 * np.sin(2 * ph)
        + 0.18 * np.sin(3 * ph)
        + 0.10 * np.sin(0.5 * ph)
    ).astype(np.float32)
    prop_air = highpass(rng.standard_normal(N_SAMPLES).astype(np.float32), 1400.0)
    return tones + 0.28 * prop_air


def make_wind_static(rng: np.random.Generator) -> np.ndarray:
    t = np.arange(N_SAMPLES, dtype=np.float64) / SR
    gust = (0.55 + 0.45 * np.sin(2 * np.pi * 0.45 * t) * np.cos(2 * np.pi * 0.17 * t)).astype(
        np.float32
    )
    wind = bandpass(rng.standard_normal(N_SAMPLES).astype(np.float32), 45.0, 420.0) * gust
    hiss = bandpass(rng.standard_normal(N_SAMPLES).astype(np.float32), 1600.0, 8500.0)
    return 1.6 * wind + 0.42 * hiss


def make_impulse_burst(rng: np.random.Generator) -> np.ndarray:
    out = lowpass(rng.standard_normal(N_SAMPLES).astype(np.float32), 400.0) * 0.08
    burst_len = int(0.06 * SR)
    bt = np.arange(burst_len, dtype=np.float32) / SR
    decay = np.exp(-bt / 0.014)
    for start_s in (0.7, 2.0, 3.4, 4.9, 6.2, 7.6, 8.9):
        i0 = int(start_s * SR)
        if i0 + burst_len >= N_SAMPLES:
            continue
        click = rng.standard_normal(burst_len).astype(np.float32) * decay
        thump = np.sin(2 * np.pi * 115.0 * bt) * np.exp(-bt / 0.025)
        out[i0 : i0 + burst_len] += 0.9 * click + 0.7 * thump
    return np.tanh(out * 1.4).astype(np.float32)


SCENARIOS = [
    (
        "vehicle_rumble",
        "Vehicle Rumble",
        "Low-frequency diesel engine rumble and cabin harmonics",
        make_vehicle_rumble,
        2.0,
    ),
    (
        "drone_whine",
        "Drone / Rotor Whine",
        "Shifting 150-600 Hz tonal motor whine with overtones and air rush",
        make_drone_whine,
        2.0,
    ),
    (
        "wind_static",
        "Wind & Static",
        "Gust-modulated low-end wind turbulence plus broadband hiss",
        make_wind_static,
        2.0,
    ),
    (
        "impulse_burst",
        "Impulse Bursts",
        "Periodic loud transient clicks and low-end thumps over ambient hum",
        make_impulse_burst,
        5.0,
    ),
]


def mix_at_snr(voice: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    noise = noise - float(np.mean(noise))
    v_rms = rms(voice)
    n_rms = rms(noise)
    if v_rms < 1e-8 or n_rms < 1e-8:
        raise ValueError("Voice or noise signal is silent.")
    target_n_rms = v_rms / (10.0 ** (snr_db / 20.0))
    mixed = voice + noise * (target_n_rms / n_rms)
    p = peak(mixed)
    if p > 0.0:
        mixed = mixed * (0.90 / p)
    return mixed.astype(np.float32)


def run_deep_filter(
    raw_path: Path, enh_path: Path, atten_lim_db: float, use_pf: bool
) -> float:
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [
            str(BIN_PATH),
            "-D",
            "-m",
            str(MODEL_PATH),
            "-a",
            str(atten_lim_db),
            "-o",
            tmp,
        ]
        if use_pf:
            cmd.append("--pf")
        cmd.append(str(raw_path))

        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        elapsed = time.perf_counter() - t0
        if proc.returncode != 0:
            raise RuntimeError(
                f"deep-filter failed on {raw_path.name}:\n"
                f"STDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
            )
        out_file = Path(tmp) / raw_path.name
        if not out_file.exists():
            raise FileNotFoundError(f"Expected output missing: {out_file}")
        enh, enh_sr = sf.read(str(out_file), dtype="float32", always_2d=True)
        enh_mono = enh.mean(axis=1)
        enh_mono = np.clip(enh_mono, -0.98, 0.98)
        sf.write(str(enh_path), enh_mono, enh_sr, subtype="PCM_16")
    return elapsed / DURATION_S


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Melouz demo WAV assets.")
    parser.add_argument("--voice", type=str, default=None, help="Path to clean voice WAV.")
    parser.add_argument(
        "--atten-lim-db",
        type=float,
        default=25.0,
        help="Attenuation limit in dB (0=none, 100=full).",
    )
    parser.add_argument("--pf", action="store_true", help="Enable DeepFilterNet post-filter.")
    args = parser.parse_args()

    if not BIN_PATH.exists():
        raise FileNotFoundError(f"Missing binary: {BIN_PATH}")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing model: {MODEL_PATH}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    voice, voice_source = load_or_make_voice(args.voice)
    rng = np.random.default_rng(42)

    entries = []
    print(f"Voice source : {voice_source}")
    print(f"Atten limit  : {args.atten_lim_db:.1f} dB | Post-filter: {args.pf}")
    print("-" * 82)
    print(f"{'Scenario':<16} {'Peak dB':>8} {'RMS Raw':>9} {'RMS Enh':>9} {'Delta':>8} {'RTF':>7}")
    print("-" * 82)

    for sid, label, desc, builder, snr_db in SCENARIOS:
        noise = builder(rng)
        raw = mix_at_snr(voice, noise, snr_db=snr_db)
        raw_name = f"{sid}_raw.wav"
        enh_name = f"{sid}_enhanced.wav"
        raw_path = OUT_DIR / raw_name
        enh_path = OUT_DIR / enh_name

        sf.write(str(raw_path), raw, SR, subtype="PCM_16")
        rtf = run_deep_filter(raw_path, enh_path, args.atten_lim_db, args.pf)

        enh, _ = sf.read(str(enh_path), dtype="float32")
        peak_raw_db = db(peak(raw))
        rms_raw_db = db(rms(raw))
        rms_enh_db = db(rms(enh))
        reduction_db = round(rms_raw_db - rms_enh_db, 2)

        print(
            f"{sid:<16} {peak_raw_db:>8.2f} {rms_raw_db:>9.2f} {rms_enh_db:>9.2f} "
            f"{reduction_db:>7.2f}dB {rtf:>6.3f}"
        )

        entries.append(
            {
                "id": sid,
                "label": label,
                "description": desc,
                "raw_file": raw_name,
                "enhanced_file": enh_name,
                "sample_rate": SR,
                "duration_s": DURATION_S,
                "snr_db": snr_db,
                "peak_db_before": peak_raw_db,
                "peak_db_after": db(peak(enh)),
                "rms_db_before": rms_raw_db,
                "rms_db_after": rms_enh_db,
                "reduction_db": reduction_db,
                "atten_lim_db": args.atten_lim_db,
                "rtf": round(rtf, 4),
            }
        )

    manifest = {
        "brand": "Melouz",
        "voice_source": voice_source,
        "sample_rate": SR,
        "atten_lim_db": args.atten_lim_db,
        "post_filter": args.pf,
        "scenarios": entries,
    }
    manifest_path = OUT_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("-" * 82)
    print(f"Saved 8 WAVs + {manifest_path.relative_to(BASE_DIR)}")


if __name__ == "__main__":
    main()
