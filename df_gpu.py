"""CUDA-accelerated DeepFilterNet3 inference using ONNX Runtime.

Implements the same DSP/streaming pipeline as DeepFilterNet's Rust `libDF`
(`libDF/src/lib.rs`, `transforms.rs`, `tract.rs`) while executing the three
ONNX graphs (enc, erb_dec, df_dec) on the CUDA execution provider.
"""

import configparser
import math
import tarfile
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

MEAN_NORM_INIT = (-60.0, -90.0)
UNIT_NORM_INIT = (0.001, 0.0001)


def _freq2erb(freq_hz: float) -> float:
    return 9.265 * math.log1p(freq_hz / (24.7 * 9.265))


def _erb2freq(n_erb: float) -> float:
    return 24.7 * 9.265 * (math.exp(n_erb / 9.265) - 1.0)


def _erb_fb(sr: int, fft_size: int, nb_bands: int, min_nb_freqs: int) -> np.ndarray:
    nyq_freq = sr / 2
    freq_width = sr / fft_size
    erb_low = _freq2erb(0.0)
    erb_high = _freq2erb(float(nyq_freq))
    erb = np.zeros(nb_bands, dtype=np.int64)
    step = (erb_high - erb_low) / nb_bands
    prev_freq = 0
    freq_over = 0
    for i in range(1, nb_bands + 1):
        fb = round(_erb2freq(erb_low + i * step) / freq_width)
        nb_freqs = fb - prev_freq - freq_over
        if nb_freqs < min_nb_freqs:
            freq_over = min_nb_freqs - nb_freqs
            nb_freqs = min_nb_freqs
        else:
            freq_over = 0
        erb[i - 1] = nb_freqs
        prev_freq = fb
    erb[-1] += 1
    too_large = int(erb.sum()) - (fft_size // 2 + 1)
    if too_large > 0:
        erb[-1] -= too_large
    return erb


def _calc_norm_alpha(sr: int, hop_size: int, tau: float) -> float:
    alpha = math.exp(-(hop_size / sr) / tau)
    a = 1.0
    precision = 3
    while a >= 1.0:
        a = round(alpha * (10**precision)) / (10**precision)
        precision += 1
    return a


class DeepFilterGPU:
    """Stateful DeepFilterNet3 enhancer executed on CUDA when available."""

    def __init__(self, model_path: Path, providers: list[str] | None = None) -> None:
        self.providers = providers or ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.active_providers: list[str] = []
        self.device = "cpu"
        self.error: str | None = None

        if "CUDAExecutionProvider" in self.providers and "CUDAExecutionProvider" in ort.get_available_providers():
            try:
                ort.preload_dlls(directory="")
            except Exception:
                pass

        with tempfile.TemporaryDirectory(prefix="melouz_dfn_") as tmp:
            with tarfile.open(model_path, "r:gz") as tar:
                tar.extractall(tmp)
            export = Path(tmp) / "tmp" / "export"

            cfg = configparser.ConfigParser()
            cfg.read(export / "config.ini")
            df_cfg = cfg["df"]
            net_cfg = cfg["deepfilternet"]

            self.sr = int(df_cfg["sr"])
            self.fft_size = int(df_cfg["fft_size"])
            self.hop_size = int(df_cfg["hop_size"])
            self.nb_erb = int(df_cfg["nb_erb"])
            self.nb_df = int(df_cfg["nb_df"])
            self.n_freqs = self.fft_size // 2 + 1
            self.df_order = int(df_cfg.get("df_order", cfg["train"].get("df_order", "5")))
            self.min_nb_erb_freqs = int(df_cfg["min_nb_erb_freqs"])
            self.conv_lookahead = int(net_cfg["conv_lookahead"])
            self.df_lookahead = int(df_cfg.get("df_lookahead", net_cfg.get("df_lookahead", "2")))
            self.lookahead = max(self.conv_lookahead, self.df_lookahead)
            if "norm_alpha" in df_cfg:
                self.alpha = float(df_cfg["norm_alpha"])
            else:
                self.alpha = _calc_norm_alpha(self.sr, self.hop_size, float(df_cfg["norm_tau"]))

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            opts.log_severity_level = 3
            self.sessions: dict[str, ort.InferenceSession] = {}
            for key, filename in (
                ("enc", "enc.onnx"),
                ("erb_dec", "erb_dec.onnx"),
                ("df_dec", "df_dec.onnx"),
            ):
                self.sessions[key] = ort.InferenceSession(
                    str(export / filename), sess_options=opts, providers=self.providers
                )

        self.active_providers = self.sessions["enc"].get_providers()
        self.device = self.active_providers[0] if self.active_providers else "cpu"

        # Vorbis analysis/synthesis window
        window_size_h = self.fft_size // 2
        pi = math.pi
        sin = np.sin(0.5 * pi * (np.arange(self.fft_size, dtype=np.float64) + 0.5) / window_size_h)
        self.window = np.sin(0.5 * pi * sin * sin).astype(np.float32)
        self.wnorm = np.float32(1.0 / (self.fft_size**2 / (2 * self.hop_size)))
        self.erb = _erb_fb(self.sr, self.fft_size, self.nb_erb, self.min_nb_erb_freqs)
        self.erb_starts = np.concatenate([[0], np.cumsum(self.erb)[:-1]]).astype(np.int64)

        self.mean_norm_init = np.linspace(MEAN_NORM_INIT[0], MEAN_NORM_INIT[1], self.nb_erb).astype(np.float32)
        self.unit_norm_init = np.linspace(UNIT_NORM_INIT[0], UNIT_NORM_INIT[1], self.nb_df).astype(np.float32)

    def _analysis(self, frame: np.ndarray, analysis_mem: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        split = self.fft_size - self.hop_size
        buf = np.concatenate([analysis_mem * self.window[:split], frame * self.window[split:]])
        analysis_mem[:-self.hop_size] = analysis_mem[self.hop_size:]
        analysis_mem[-self.hop_size:] = frame
        spec = np.fft.rfft(buf.astype(np.float64)) * self.wnorm
        return spec, analysis_mem

    def _synthesis(self, spec: np.ndarray, synthesis_mem: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # realfft irfft is unnormalized, whereas numpy divides by fft_size.
        x = np.fft.irfft(spec, n=self.fft_size) * self.fft_size
        x *= self.window
        out = x[: self.hop_size] + synthesis_mem
        split = len(synthesis_mem) - self.hop_size
        if split > 0:
            synthesis_mem[:split] += x[self.hop_size : self.hop_size + split]
            synthesis_mem[split:] = x[self.hop_size + split :]
        else:
            synthesis_mem[:] = x[self.hop_size : self.hop_size + len(synthesis_mem)]
        return out.astype(np.float32), synthesis_mem

    def _compute_features(
        self, spec: np.ndarray, mean_state: np.ndarray, unit_state: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        power = (spec.real**2 + spec.imag**2).astype(np.float64)
        erb_power = np.add.reduceat(power, self.erb_starts) / self.erb
        erb_db = (np.log10(erb_power + 1e-10) * 10.0).astype(np.float32)
        mean_state[:] = erb_db * (1.0 - self.alpha) + mean_state * self.alpha
        feat_erb = ((erb_db - mean_state) / 40.0).astype(np.float32)

        cplx = spec[: self.nb_df].astype(np.complex128)
        unit_state[:] = np.abs(cplx) * (1.0 - self.alpha) + unit_state * self.alpha
        feat_cplx = (cplx / np.sqrt(unit_state)).astype(np.complex64)
        return feat_erb, feat_cplx, mean_state, unit_state

    def process(
        self,
        audio_48k: np.ndarray,
        atten_lim_db: float = 25.0,
        post_filter: bool = False,
    ) -> np.ndarray:
        """Enhance a 48 kHz mono float32 array, returning an array of the same length."""
        audio = np.asarray(audio_48k, dtype=np.float32)
        if audio.size == 0:
            return audio.copy()

        atten_lim_db = float(np.clip(abs(atten_lim_db), 0.0, 100.0))
        atten_lim = None if atten_lim_db >= 100.0 else 10.0 ** (-atten_lim_db / 20.0)
        if atten_lim == 1.0:
            return audio.copy()

        n_frames = int(math.ceil(audio.size / self.hop_size))
        padded = np.zeros(n_frames * self.hop_size, dtype=np.float32)
        padded[: audio.size] = audio
        frames = padded.reshape(n_frames, self.hop_size)

        analysis_mem = np.zeros(self.fft_size - self.hop_size, dtype=np.float32)
        synthesis_mem = np.zeros(self.fft_size - self.hop_size, dtype=np.float32)
        mean_state = self.mean_norm_init.copy()
        unit_state = self.unit_norm_init.copy()

        specs: list[np.ndarray] = []
        erb_feats: list[np.ndarray] = []
        cplx_feats: list[np.ndarray] = []
        active: list[bool] = []
        skip_counter = 0

        for frame in frames:
            rms = float(np.mean(frame * frame))
            if rms < 1e-7:
                skip_counter += 1
            else:
                skip_counter = 0
            if skip_counter > 5:
                specs.append(None)  # type: ignore[arg-type]
                erb_feats.append(None)  # type: ignore[arg-type]
                cplx_feats.append(None)  # type: ignore[arg-type]
                active.append(False)
                continue

            spec, analysis_mem = self._analysis(frame, analysis_mem)
            e, c, mean_state, unit_state = self._compute_features(spec, mean_state, unit_state)
            specs.append(spec)
            erb_feats.append(e)
            cplx_feats.append(c)
            active.append(True)

        valid_idx = np.flatnonzero(active)
        if valid_idx.size == 0:
            return np.zeros_like(audio)

        s = len(valid_idx)
        feat_erb = np.stack([erb_feats[i] for i in valid_idx])[None, None, :, :].astype(np.float32)
        cplx = np.stack([cplx_feats[i] for i in valid_idx]).astype(np.complex64)
        feat_spec = np.stack([cplx.real, cplx.imag], axis=0)[None, :, :, :].astype(np.float32)

        enc_out = self.sessions["enc"].run(
            None, {"feat_erb": feat_erb, "feat_spec": feat_spec}
        )
        e0, e1, e2, e3, emb, c0, lsnr = enc_out
        lsnr = lsnr.reshape(-1).astype(np.float32)

        erb_dec_out = self.sessions["erb_dec"].run(
            None, {"emb": emb, "e3": e3, "e2": e2, "e1": e1, "e0": e0}
        )[0]
        gains = erb_dec_out.reshape(s, self.nb_erb).astype(np.float32)

        df_dec_out = self.sessions["df_dec"].run(None, {"emb": emb, "c0": c0})[0]
        coefs = df_dec_out.reshape(s, self.nb_df, self.df_order, 2).astype(np.complex64)
        # ONNX outputs [real, imag] interleaved in the last axis.
        coefs = coefs[..., 0] + 1j * coefs[..., 1]

        # Defaults from the Rust `deep-filter` CLI (enhance_wav.rs)
        min_db_thresh = -15.0
        max_db_erb_thresh = 35.0
        max_db_df_thresh = 35.0
        pf_beta = 0.02
        apply_erb_flags = (lsnr >= min_db_thresh) & (lsnr <= max_db_erb_thresh)
        apply_df_flags = (lsnr >= min_db_thresh) & (lsnr <= max_db_df_thresh)

        # Map global frame index -> position in batched model outputs
        batch_pos = np.full(n_frames, -1, dtype=np.int64)
        batch_pos[valid_idx] = np.arange(s, dtype=np.int64)

        zero_spec = np.zeros(self.n_freqs, dtype=np.complex128)
        rolling_y: list[np.ndarray | None] = [zero_spec] * (self.df_order + self.conv_lookahead)
        rolling_x: list[np.ndarray | None] = [zero_spec] * max(self.df_order, self.lookahead)
        out = np.zeros(n_frames * self.hop_size, dtype=np.float32)

        for t in range(n_frames):
            if not active[t]:
                continue
            spec = specs[t]
            assert spec is not None
            rolling_y.pop(0)
            rolling_x.pop(0)
            rolling_y.append(spec)
            rolling_x.append(spec)

            b = int(batch_pos[t])
            lsnr_t = float(lsnr[b])
            if lsnr_t < min_db_thresh:
                apply_gains, apply_df = True, False
                gain_t = np.zeros(self.nb_erb, dtype=np.float32)
            elif lsnr_t > max_db_erb_thresh:
                apply_gains, apply_df = False, False
                gain_t = None
            elif lsnr_t > max_db_df_thresh:
                apply_gains, apply_df = True, False
                gain_t = gains[b]
            else:
                apply_gains, apply_df = True, True
                gain_t = gains[b]

            spec_enh = rolling_y[self.df_order - 1]
            assert spec_enh is not None
            if gain_t is not None:
                spec_enh = spec_enh.copy()
                gain_per_bin = np.repeat(gain_t, self.erb)
                spec_enh *= gain_per_bin.astype(np.float64)

            if apply_df:
                spec_enh = spec_enh.copy()
                spec_enh[: self.nb_df] = 0
                coef_t = coefs[b]
                for k in range(self.df_order):
                    past = rolling_x[k]
                    if past is not None:
                        spec_enh[: self.nb_df] += past[: self.nb_df] * coef_t[:, k]

            spec_noisy = rolling_x[max(self.df_order, self.lookahead) - self.lookahead - 1]
            assert spec_noisy is not None

            if post_filter and apply_erb_flags[b]:
                g = np.clip(np.abs(spec_enh) / (np.abs(spec_noisy) + 1e-12), 1e-12, 1.0)
                g_sin = g * np.sin(g * np.float32(math.pi / 2.0))
                pf = (pf_beta + 1.0) / (1.0 + pf_beta * (g / g_sin) ** 2)
                spec_enh = spec_enh * pf

            if atten_lim is not None:
                spec_enh = spec_enh * (1.0 - atten_lim) + spec_noisy * atten_lim

            enh_frame, synthesis_mem = self._synthesis(spec_enh, synthesis_mem)
            out[t * self.hop_size : (t + 1) * self.hop_size] = enh_frame

        # Match `deep-filter -D`: compensate STFT + model lookahead delay.
        delay = (self.fft_size - self.hop_size) + self.lookahead * self.hop_size
        enh = out[delay:]
        if enh.size == 0:
            enh = np.zeros_like(audio)
        return np.clip(enh, -0.98, 0.98).astype(np.float32)
