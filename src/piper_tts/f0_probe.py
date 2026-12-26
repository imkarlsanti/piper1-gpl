"""Fast vectorized YIN F0 tracker, linear Ridge F0/voicing/RMS probe, and latent prosody scorer.

Predicts frame-aligned voicing, F0 (semitones rel. to voice median), and log-RMS directly
from Piper's `flow` latent `z` `(K, 192, T)` (with +-2 or +-3 frame context) so Best-of-K
candidate selection only decodes the winning candidate through HiFi-GAN once.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

HOP_LENGTH = 256
SAMPLE_RATE = 22050


def _median_filter_1d_5(arr: np.ndarray) -> np.ndarray:
    """5-tap median filter ignoring NaNs (cleans octave jumps cleanly in pure NumPy)."""
    n = len(arr)
    if n < 3:
        return arr.copy()
    padded = np.pad(arr, (2, 2), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, 5)
    out = arr.copy()
    valid = np.isfinite(arr)
    if np.any(valid):
        # Use nanmedian only on voiced frames
        with np.errstate(all="ignore"):
            med = np.nanmedian(windows[valid], axis=1)
        out[valid] = med
    return out


def extract_frame_targets_fast(
    audio: np.ndarray,
    n_frames: int,
    sr: int = SAMPLE_RATE,
    hop: int = HOP_LENGTH,
    win: int = 1024,
    fmin: float = 80.0,
    fmax: float = 400.0,
    aper_thresh: float = 0.15,
    db_thresh: float = -45.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized frame-aligned YIN F0 (Hz), voicing (0/1), log-RMS (dB), and aperiodicity.

    Window of `win` samples is centered exactly at `hop * t + hop // 2` for every frame `t`.
    Runs in ~2 ms per utterance in pure NumPy.
    """
    sig = np.asarray(audio, dtype=np.float64).reshape(-1)
    peak = float(np.max(np.abs(sig))) + 1e-12
    half = win // 2

    # Pad signal so frame t center (hop*t + hop//2) always has full [center-half, center+half)
    need_len = (n_frames - 1) * hop + hop // 2 + half
    pad_right = max(0, need_len - len(sig))
    padded = np.pad(sig, (half, pad_right + half), mode="constant")

    # Start index in `padded` for frame t is `t * hop + hop // 2`
    starts = np.arange(n_frames) * hop + (hop // 2)
    # Build (n_frames, win) view using stride tricks
    stride = padded.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        padded[hop // 2 :],
        shape=(n_frames, win),
        strides=(hop * stride, stride),
    )

    # Frame RMS in dB relative to utterance peak
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-15)
    rms_db = 20.0 * np.log10(rms / peak + 1e-12)

    # Vectorized YIN CMNDF over all n_frames at once
    tau_min = max(2, int(sr / fmax))
    tau_max = min(win // 2 - 1, int(sr / fmin))
    w = win - tau_max  # correlation window length

    x0 = frames[:, :w]  # (T, w)
    e0 = np.sum(x0 * x0, axis=1, keepdims=True)  # (T, 1)

    cs = np.concatenate(
        [np.zeros((n_frames, 1), dtype=np.float64), np.cumsum(frames * frames, axis=1)],
        axis=1,
    )
    taus = np.arange(1, tau_max + 1)
    e_tau = cs[:, taus + w] - cs[:, taus]  # (T, tau_max)

    nfft = 1 << (win + w - 1).bit_length()
    spec_f = np.fft.rfft(frames, n=nfft, axis=1)
    spec_0 = np.fft.rfft(x0, n=nfft, axis=1)
    r = np.fft.irfft(spec_f * np.conj(spec_0), n=nfft, axis=1)[:, 1 : tau_max + 1]

    diff = np.maximum(0.0, e0 + e_tau - 2.0 * r)
    cum = np.cumsum(diff, axis=1) + 1e-12
    cmndf = diff * taus[None, :] / cum  # (T, tau_max)

    band = cmndf[:, tau_min - 1 : tau_max]
    best_rel = np.argmin(band, axis=1)
    rows = np.arange(n_frames)
    aper = band[rows, best_rel]
    tau_est = (tau_min + best_rel).astype(np.float64)

    # Parabolic refinement around local minimum
    inner = (best_rel > 0) & (best_rel < band.shape[1] - 1)
    if np.any(inner):
        ri = rows[inner]
        bi = best_rel[inner]
        y0 = band[ri, bi - 1]
        y1 = band[ri, bi]
        y2 = band[ri, bi + 1]
        denom = 2.0 * (y0 - 2.0 * y1 + y2)
        safe = np.abs(denom) > 1e-12
        delta = np.zeros_like(denom)
        delta[safe] = np.clip((y0[safe] - y2[safe]) / denom[safe], -0.5, 0.5)
        tau_est[inner] += delta

    voiced = (aper < aper_thresh) & (rms_db > db_thresh)
    f0_hz = np.full(n_frames, np.nan, dtype=np.float64)
    f0_hz[voiced] = sr / tau_est[voiced]

    # Clean isolated octave jumps with 5-frame median
    f0_hz = _median_filter_1d_5(f0_hz)
    return f0_hz, voiced.astype(np.float32), rms_db.astype(np.float32), aper.astype(np.float32)


def build_context_features(
    z_single: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    ctx_radius: int = 2,
) -> np.ndarray:
    """Build standardized context-windowed features `(T, C * (2*r + 1))` from `z` `(C, T)`.

    Also supports batched input `(K, C, T)` -> returns `(K, T, C * (2*r + 1))`.
    """
    if z_single.ndim == 2:
        # (C, T) -> (T, C)
        x = (z_single.T - mu[None, :]) / sigma[None, :]
        T, C = x.shape
        if ctx_radius == 0:
            return np.ascontiguousarray(x, dtype=np.float32)
        xp = np.pad(x, ((ctx_radius, ctx_radius), (0, 0)), mode="edge")
        # Concatenate shifted views
        cols = [xp[offset : offset + T] for offset in range(2 * ctx_radius + 1)]
        return np.ascontiguousarray(np.concatenate(cols, axis=1), dtype=np.float32)

    if z_single.ndim == 3:
        K, C, T = z_single.shape
        x = (np.transpose(z_single, (0, 2, 1)) - mu[None, None, :]) / sigma[None, None, :]
        if ctx_radius == 0:
            return np.ascontiguousarray(x, dtype=np.float32)
        xp = np.pad(x, ((0, 0), (ctx_radius, ctx_radius), (0, 0)), mode="edge")
        cols = [xp[:, offset : offset + T, :] for offset in range(2 * ctx_radius + 1)]
        return np.ascontiguousarray(np.concatenate(cols, axis=2), dtype=np.float32)

    raise ValueError(f"Expected 2D or 3D latent array, got shape {z_single.shape}")


def score_prosody_from_tracks(
    f0_st: np.ndarray,
    voiced: np.ndarray,
    rms_db: np.ndarray,
    is_question: bool = False,
) -> float:
    """Unified prosody quality score used on BOTH real YIN tracks and probe predictions.

    Rewards expressive Mexican Spanish pitch range (IQR ~ 2.5..4.8 st), smooth pitch contour
    (low jitter), clean voicing proportion, natural speech energy dynamics, and rising final
    pitch contour on yes/no questions.
    """
    v_mask = np.asarray(voiced) > 0.5
    if f0_st.shape != v_mask.shape:
        raise ValueError("Shape mismatch between f0_st and voiced")

    v_mask = v_mask & np.isfinite(f0_st)
    n_voiced = int(np.sum(v_mask))
    if n_voiced < 6:
        return 0.0

    f0_v = f0_st[v_mask]
    q25, q75 = np.percentile(f0_v, [25, 75])
    iqr_st = float(q75 - q25)
    # Expressive MX Spanish IQR bell centered at 3.5 semitones
    expr_score = float(np.exp(-0.5 * ((iqr_st - 3.5) / 1.7) ** 2))

    # Pitch smoothness: penalize harsh frame-to-frame jumps > 2.5 st inside voiced runs
    diffs = np.abs(np.diff(f0_st))
    both_v = v_mask[:-1] & v_mask[1:]
    if np.any(both_v):
        v_diffs = diffs[both_v]
        rough = float(np.mean(v_diffs > 2.5))
        smooth_score = max(0.0, 1.0 - 4.0 * rough)
    else:
        smooth_score = 0.5

    # Natural dynamics from active frames (> -35 dB)
    active_rms = rms_db[rms_db > -35.0]
    if len(active_rms) >= 6:
        dyn_db = float(np.percentile(active_rms, 85) - np.percentile(active_rms, 25))
        dyn_score = float(np.exp(-0.5 * ((dyn_db - 8.5) / 4.5) ** 2))
    else:
        dyn_score = 0.5

    # Question-ending melodic rise bonus (last 20% voiced frames vs middle)
    q_bonus = 0.0
    if is_question and n_voiced >= 12:
        k_tail = max(4, n_voiced // 5)
        tail_rise = float(np.median(f0_v[-k_tail:]) - np.median(f0_v[:-k_tail]))
        # Reward rising final contour (+0.5 to +5 st) on questions
        q_bonus = 0.20 * float(np.clip(tail_rise / 3.0, -0.5, 1.0))

    return 0.55 * expr_score + 0.25 * smooth_score + 0.20 * dyn_score + q_bonus


@dataclass
class LinearF0Probe:
    """Closed-form Ridge linear probe predicting (voicing, F0_st, log_rms) from latent `z`."""

    mu: np.ndarray            # (192,) float32
    sigma: np.ndarray         # (192,) float32
    ctx_radius: int           # 2 or 3
    w_voicing: np.ndarray     # (D,) float32
    b_voicing: float
    w_f0: np.ndarray          # (D,) float32
    b_f0: float
    w_rms: np.ndarray         # (D,) float32
    b_rms: float
    f0_median_hz: float
    lam_voicing: float
    lam_f0: float
    lam_rms: float
    model_sha256: str = ""
    target_tensor: str = "z"  # "z" or "z_p"
    metrics: Optional[Dict[str, float]] = None

    def predict(self, z: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict `(f0_st, voiced_prob, rms_db)` for `z` `(C, T)` or batched `(K, C, T)`."""
        feats = build_context_features(z, self.mu, self.sigma, self.ctx_radius)
        v_pred = feats @ self.w_voicing + self.b_voicing
        f0_pred = feats @ self.w_f0 + self.b_f0
        rms_pred = feats @ self.w_rms + self.b_rms

        if z.ndim == 2:
            # Smooth predicted F0 with 5-frame median on voiced frames
            v_bin = v_pred > 0.5
            f0_out = np.where(v_bin, f0_pred, np.nan)
            f0_out = _median_filter_1d_5(f0_out)
            return f0_out, v_pred, rms_pred

        # Batched (K, T)
        K = z.shape[0]
        f0_batch = np.empty_like(f0_pred, dtype=np.float64)
        for k in range(K):
            v_bin = v_pred[k] > 0.5
            f0_k = np.where(v_bin, f0_pred[k], np.nan)
            f0_batch[k] = _median_filter_1d_5(f0_k)
        return f0_batch, v_pred, rms_pred

    def score_batch(self, z_batch: np.ndarray, is_question: bool = False) -> np.ndarray:
        """Score K candidates `(K, 192, T)` using the probe's predicted F0/voicing/RMS."""
        f0_b, v_b, rms_b = self.predict(z_batch)
        scores = np.zeros(z_batch.shape[0], dtype=np.float64)
        for k in range(z_batch.shape[0]):
            scores[k] = score_prosody_from_tracks(
                f0_b[k], v_b[k], rms_b[k], is_question=is_question
            )
        return scores

    def center_f0_direction(self) -> np.ndarray:
        """Return the unit-step delta in raw `z` (192,) space corresponding to +1 semitone F0.

        Uses the center-frame slice of `w_f0` transformed back through `sigma`:
            delta_z_std = w_center / ||w_center||^2   ->   delta_z = sigma * delta_z_std
        """
        C = self.mu.shape[0]
        c0 = self.ctx_radius * C
        w_center = self.w_f0[c0 : c0 + C].astype(np.float64)
        denom = float(np.dot(w_center, w_center)) + 1e-12
        # Moving z_std along w_center / ||w_center||^2 moves center-frame linear F0 by +1 st
        # Note: across a smooth plateau of length >= 2r+1, all context slices contribute too!
        # Account for the sum of all context weights so plateau shift ≈ +1.0 semitone accurately:
        w_sum = np.zeros(C, dtype=np.float64)
        for offset in range(2 * self.ctx_radius + 1):
            w_sum += self.w_f0[offset * C : (offset + 1) * C]
        plateau_denom = float(np.dot(w_sum, w_center)) + 1e-12
        scale = 1.0 / plateau_denom if plateau_denom > 1e-6 else 1.0 / denom
        return (self.sigma.astype(np.float64) * w_center * scale).astype(np.float32)

    def steer_latent_f0(
        self,
        z: np.ndarray,
        semitone_curve: np.ndarray,
    ) -> np.ndarray:
        """Experimental: shift latent `z` `(1, 192, T)` or `(192, T)` by `semitone_curve` `(T,)`."""
        direction = self.center_f0_direction()  # (192,)
        curve = np.asarray(semitone_curve, dtype=np.float32).reshape(-1)
        out = z.copy()
        if out.ndim == 3:
            out[0] = out[0] + direction[:, None] * curve[None, :]
        else:
            out = out + direction[:, None] * curve[None, :]
        return np.ascontiguousarray(out, dtype=np.float32)

    def save(self, path: Path) -> None:
        import json

        np.savez_compressed(
            str(path),
            mu=self.mu.astype(np.float32),
            sigma=self.sigma.astype(np.float32),
            ctx_radius=np.array(self.ctx_radius, dtype=np.int64),
            w_voicing=self.w_voicing.astype(np.float32),
            b_voicing=np.array(self.b_voicing, dtype=np.float32),
            w_f0=self.w_f0.astype(np.float32),
            b_f0=np.array(self.b_f0, dtype=np.float32),
            w_rms=self.w_rms.astype(np.float32),
            b_rms=np.array(self.b_rms, dtype=np.float32),
            f0_median_hz=np.array(self.f0_median_hz, dtype=np.float32),
            lam_voicing=np.array(self.lam_voicing, dtype=np.float32),
            lam_f0=np.array(self.lam_f0, dtype=np.float32),
            lam_rms=np.array(self.lam_rms, dtype=np.float32),
            model_sha256=np.array(self.model_sha256),
            target_tensor=np.array(self.target_tensor),
            metrics_json=np.array(json.dumps(self.metrics or {})),
        )

    @classmethod
    def load(cls, path: Path) -> "LinearF0Probe":
        import json

        d = np.load(str(path), allow_pickle=False)
        metrics = json.loads(str(d["metrics_json"])) if "metrics_json" in d else None
        return cls(
            mu=d["mu"].astype(np.float32),
            sigma=d["sigma"].astype(np.float32),
            ctx_radius=int(d["ctx_radius"]),
            w_voicing=d["w_voicing"].astype(np.float32),
            b_voicing=float(d["b_voicing"]),
            w_f0=d["w_f0"].astype(np.float32),
            b_f0=float(d["b_f0"]),
            w_rms=d["w_rms"].astype(np.float32),
            b_rms=float(d["b_rms"]),
            f0_median_hz=float(d["f0_median_hz"]),
            lam_voicing=float(d["lam_voicing"]),
            lam_f0=float(d["lam_f0"]),
            lam_rms=float(d["lam_rms"]),
            model_sha256=str(d["model_sha256"]),
            target_tensor=str(d["target_tensor"]),
            metrics=metrics,
        )


def solve_ridge_closed_form(
    xtx: np.ndarray,
    xty: np.ndarray,
    sum_x: np.ndarray,
    sum_y: float,
    n_samples: int,
    lam: float,
) -> Tuple[np.ndarray, float]:
    """Solve centered Ridge regression `(X_c^T X_c + lam I) w = X_c^T y_c` without storing X."""
    n = float(n_samples)
    mx = sum_x / n
    my = sum_y / n
    # Centered covariance & cross-covariance: X_c^T X_c = X^T X - n * mx mx^T
    cov_xx = xtx - n * np.outer(mx, mx)
    cov_xy = xty - n * mx * my
    D = cov_xx.shape[0]
    A = cov_xx + lam * np.eye(D, dtype=np.float64)
    w = np.linalg.solve(A, cov_xy)
    b = my - float(np.dot(mx, w))
    return w.astype(np.float32), float(b)
