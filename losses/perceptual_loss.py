"""
Perceptual Audio-Domain Losses for CRP Stage-2 Fine-tuning.

Adapted from the reference:
  Rethinking Flow and Diffusion Bridge Models for Speech Enhancement
  (fdbm/loss.py — BridgeModel._loss)

This module provides several composable audio-domain loss components
and a master PerceptualAudioLoss class with selectable "modes" that
mirror the reference paper's loss configurations:

  - hybrid       :  SpecMagSisnrLoss  (70·mag + 30·ri + sisnr)
  - mel          :  MultiScaleMel(7 scales)  + MultiScaleSTFT
  - melphase     :  MultiScaleMel + MultiScaleSTFT + Phase(IP+GD+PTD)
  - stft         :  MultiScaleSTFT only
  - sisdr        :  SI-SDR only
  - full         :  All of the above, each with configurable weight

All inputs are expected to be [B, 1, T] (batch of mono waveforms).
"""

import functools
import typing
from typing import List, Optional, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


# =====================================================================
#  1. Phase Loss (IP + GD + PTD)
# =====================================================================
class PhaseLoss(nn.Module):
    """
    Phase-aware loss consisting of three components:
      - Instantaneous Phase (IP) loss
      - Group Delay (GD) loss
      - Phase Time Difference (PTD) loss

    Uses the STFT computed externally (complex spectrogram).

    Args:
        n_fft:        STFT FFT size
        hop_length:   STFT hop
        win_length:   STFT window size
    """

    def __init__(self, n_fft: int = 512, hop_length: int = 256,
                 win_length: int = 512):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        nfreqs = n_fft // 2 + 1
        # Finite-difference matrices for Group Delay and PTD
        self.register_buffer(
            "GD_matrix",
            torch.triu(torch.ones(nfreqs, nfreqs), diagonal=1)
            - torch.triu(torch.ones(nfreqs, nfreqs), diagonal=2)
            - torch.eye(nfreqs),
        )
        # PTD_matrix is built dynamically since frame count varies

    @staticmethod
    def _unwrap(x: torch.Tensor) -> torch.Tensor:
        return torch.abs(x - 2 * torch.pi * torch.round(x / (2 * torch.pi)))

    def forward(self, est: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        """
        Args:
            est: estimated waveform [B, 1, T]
            ref: reference waveform [B, 1, T]
        Returns:
            scalar phase loss
        """
        window = torch.hann_window(self.win_length, device=est.device)
        spec_est = torch.stft(est.reshape(-1, est.shape[-1]),
                              n_fft=self.n_fft, hop_length=self.hop_length,
                              win_length=self.win_length, window=window,
                              return_complex=True)
        spec_ref = torch.stft(ref.reshape(-1, ref.shape[-1]),
                              n_fft=self.n_fft, hop_length=self.hop_length,
                              win_length=self.win_length, window=window,
                              return_complex=True)
        # spec shape: [B, F, T_frames]
        phase_est = torch.angle(spec_est)
        phase_ref = torch.angle(spec_ref)

        T_frames = phase_est.shape[-1]
        # Build PTD matrix dynamically
        PTD_matrix = (
            torch.triu(torch.ones(T_frames, T_frames, device=est.device), diagonal=1)
            - torch.triu(torch.ones(T_frames, T_frames, device=est.device), diagonal=2)
            - torch.eye(T_frames, device=est.device)
        )

        GD_matrix = self.GD_matrix.to(est.device)
        # Group Delay: differentiate along frequency axis
        GD_ref = torch.matmul(phase_ref.permute(0, 2, 1), GD_matrix)
        GD_est = torch.matmul(phase_est.permute(0, 2, 1), GD_matrix)
        # PTD: differentiate along time axis
        PTD_ref = torch.matmul(phase_ref, PTD_matrix)
        PTD_est = torch.matmul(phase_est, PTD_matrix)

        IP_loss = torch.mean(self._unwrap(phase_ref - phase_est))
        GD_loss = torch.mean(self._unwrap(GD_ref - GD_est))
        PTD_loss = torch.mean(self._unwrap(PTD_ref - PTD_est))

        return IP_loss + GD_loss + PTD_loss


# =====================================================================
#  2. SI-SDR Loss
# =====================================================================
class SISDRLoss(nn.Module):
    """
    Scale-Invariant Signal-to-Distortion Ratio (SI-SDR) loss.
    Returns negative SI-SDR (so that minimizing the loss maximizes SI-SDR).
    """

    def __init__(self, scaling: bool = True, zero_mean: bool = True,
                 clip_min: Optional[float] = None):
        super().__init__()
        self.scaling = scaling
        self.zero_mean = zero_mean
        self.clip_min = clip_min

    def forward(self, est: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        """
        Args:
            est: [B, 1, T] estimated
            ref: [B, 1, T] reference
        """
        eps = 1e-8
        nb = ref.shape[0]
        # Flatten to [B, T, 1]
        ref_ = ref.reshape(nb, 1, -1).permute(0, 2, 1)
        est_ = est.reshape(nb, 1, -1).permute(0, 2, 1)

        if self.zero_mean:
            ref_ = ref_ - ref_.mean(dim=1, keepdim=True)
            est_ = est_ - est_.mean(dim=1, keepdim=True)

        ref_energy = (ref_ ** 2).sum(dim=-2) + eps
        dot = (est_ * ref_).sum(dim=-2) + eps
        scale = (dot / ref_energy).unsqueeze(1) if self.scaling else 1

        e_true = scale * ref_
        e_res = est_ - e_true
        signal = (e_true ** 2).sum(dim=1)
        noise = (e_res ** 2).sum(dim=1)
        sdr = -10 * torch.log10(signal / noise + eps)

        if self.clip_min is not None:
            sdr = torch.clamp(sdr, min=self.clip_min)
        return sdr.mean()


# =====================================================================
#  3. Multi-Scale STFT Loss
# =====================================================================
class MultiScaleSTFTLoss(nn.Module):
    """
    Multi-scale STFT loss: L1 on magnitude + L1 on log-magnitude.
    Reference: Engel et al., "DDSP: Differentiable Digital Signal Processing", ICLR 2019.
    """

    def __init__(
        self,
        win_lengths: List[int] = [2048, 512],
        hop_lengths: List[int] = [512, 128],
        n_ffts: List[int] = [2048, 512],
        clamp_eps: float = 1e-5,
        mag_weight: float = 1.0,
        log_weight: float = 1.0,
        pow: float = 2.0,
    ):
        super().__init__()
        self.stft_params = [
            {"win_length": w, "hop_length": h, "n_fft": n}
            for w, h, n in zip(win_lengths, hop_lengths, n_ffts)
        ]
        self.clamp_eps = clamp_eps
        self.mag_weight = mag_weight
        self.log_weight = log_weight
        self.pow = pow
        self.loss_fn = nn.L1Loss()

    def forward(self, est: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        loss = 0.0
        for s in self.stft_params:
            window = torch.hann_window(s["win_length"], device=est.device)
            X = torch.stft(est.reshape(-1, est.shape[-1]),
                           window=window, return_complex=True, **s)
            Y = torch.stft(ref.reshape(-1, ref.shape[-1]),
                           window=window, return_complex=True, **s)
            X_mag, Y_mag = X.abs(), Y.abs()
            loss += self.log_weight * self.loss_fn(
                X_mag.clamp(min=self.clamp_eps).pow(self.pow).log10(),
                Y_mag.clamp(min=self.clamp_eps).pow(self.pow).log10(),
            )
            loss += self.mag_weight * self.loss_fn(X_mag, Y_mag)
        return loss


# =====================================================================
#  4. Multi-Scale Mel Spectrogram Loss
# =====================================================================
class MelSpectrogramLoss(nn.Module):
    """
    Multi-scale Mel spectrogram loss.

    Default 7-scale configuration (matching reference paper):
        n_mels     = [5, 10, 20, 40, 80, 160, 210]
        win/n_fft  = [32, 64, 128, 256, 512, 1024, 2048]
        hop        = [8, 16, 32, 64, 128, 256, 512]
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        n_mels: List[int] = [5, 10, 20, 40, 80, 160, 210],
        win_lengths: List[int] = [32, 64, 128, 256, 512, 1024, 2048],
        hop_lengths: List[int] = [8, 16, 32, 64, 128, 256, 512],
        n_ffts: List[int] = [32, 64, 128, 256, 512, 1024, 2048],
        clamp_eps: float = 1e-5,
        mag_weight: float = 1.0,
        log_weight: float = 1.0,
        pow: float = 2.0,
    ):
        super().__init__()
        self.stft_params = [
            {"win_length": w, "hop_length": h, "n_fft": n}
            for w, h, n in zip(win_lengths, hop_lengths, n_ffts)
        ]
        self.sample_rate = sample_rate
        self.n_mels_list = n_mels
        self.clamp_eps = clamp_eps
        self.mag_weight = mag_weight
        self.log_weight = log_weight
        self.pow = pow
        self.loss_fn = nn.L1Loss()
        for i, (n_mels, s) in enumerate(zip(self.n_mels_list, self.stft_params)):
            mel_basis_np = self._get_mel_filters(self.sample_rate, s["n_fft"], n_mels)
            self.register_buffer(f"mel_basis_{i}", torch.from_numpy(mel_basis_np).float())
        # ==============================================

    @staticmethod
    @functools.lru_cache(None)
    def _get_mel_filters(sr: int, n_fft: int, n_mels: int):
        from librosa.filters import mel as librosa_mel_fn
        return librosa_mel_fn(sr=sr, n_fft=n_fft, n_mels=n_mels)

    def forward(self, est: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        loss = 0.0
        for i, (n_mels, s) in zip(self.n_mels_list, self.stft_params):
            window = torch.hann_window(s["win_length"], device=est.device)
            X = torch.stft(est.reshape(-1, est.shape[-1]),
                           window=window, return_complex=True, **s)
            Y = torch.stft(ref.reshape(-1, ref.shape[-1]),
                           window=window, return_complex=True, **s)
            
            mel_basis = getattr(self, f"mel_basis_{i}") 
            
            X_mel = self._to_mel_fast(X.abs(), mel_basis)
            Y_mel = self._to_mel_fast(Y.abs(), mel_basis)
            # ==============================================
            
            X_mel = self._to_mel(X.abs(), n_mels, s["n_fft"], est.device)
            Y_mel = self._to_mel(Y.abs(), n_mels, s["n_fft"], ref.device)

            if self.log_weight > 0:
                loss += self.log_weight * self.loss_fn(
                    X_mel.clamp(min=self.clamp_eps).pow(self.pow).log10(),
                    Y_mel.clamp(min=self.clamp_eps).pow(self.pow).log10(),
                )
            if self.mag_weight > 0:
                loss += self.mag_weight * self.loss_fn(X_mel, Y_mel)
        return loss

    def _to_mel(self, magnitude, n_mels, n_fft, device):
        mel_basis = self._get_mel_filters(self.sample_rate, n_fft, n_mels)
        mel_basis = torch.from_numpy(mel_basis).float().to(device)
        # magnitude: [B, F, T] → [B, T, F] @ [F, n_mels] → [B, T, n_mels] → [B, n_mels, T]
        mel = magnitude.transpose(-2, -1) @ mel_basis.T
        return mel.transpose(-1, -2)


# =====================================================================
#  5. SpecMagSisnrLoss
#     (Reference: data_prediction_hybrid mode, marked as "crp loss")
# =====================================================================
class SpecMagSisnrLoss(nn.Module):
    """
    Combined spectral magnitude + real-imaginary + SI-SNR loss.

    This is the "data_prediction_hybrid" loss,
    combining three complementary objectives:

      L = w_mag · MagLoss + w_ri · RILoss + w_sisnr · SISNRLoss

    Default weights: w_mag=70, w_ri=30, w_sisnr=1.

    Args:
        n_fft:       STFT FFT size
        hop_length:  STFT hop
        win_length:  window size
        w_mag:       compressed magnitude weight
        w_ri:        real-imaginary weight
        w_sisnr:     SI-SNR weight
    """

    def __init__(self, n_fft: int = 512, hop_length: int = 256,
                 win_length: int = 512,
                 w_mag: float = 70.0, w_ri: float = 30.0,
                 w_sisnr: float = 1.0):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.w_mag = w_mag
        self.w_ri = w_ri
        self.w_sisnr = w_sisnr

    def _stft(self, x: torch.Tensor) -> torch.Tensor:
        window = torch.hann_window(self.win_length, device=x.device)
        return torch.stft(x, n_fft=self.n_fft, hop_length=self.hop_length,
                          win_length=self.win_length, window=window,
                          return_complex=True)

    def forward(self, est: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        """
        Args:
            est: [B, 1, T] estimated waveform
            ref: [B, 1, T] reference waveform
        Returns:
            scalar combined loss
        """
        est_flat = est.reshape(-1, est.shape[-1])
        ref_flat = ref.reshape(-1, ref.shape[-1])

        spec_est = self._stft(est_flat)
        spec_ref = self._stft(ref_flat)

        est_mag = torch.abs(spec_est) + 1e-12
        ref_mag = torch.abs(spec_ref) + 1e-12
        B, F, T = spec_est.shape

        # (a) Compressed magnitude MSE: ||mag^0.3 - mag^0.3||^2
        loss_mag = torch.mean(torch.square(est_mag.pow(0.3) - ref_mag.pow(0.3)))

        # (b) Normalized RI loss: ||spec/mag^0.7 - spec/mag^0.7||_2^2 / (B·F·T)
        loss_ri = torch.square(
            torch.norm(spec_est / est_mag.pow(0.7) - spec_ref / ref_mag.pow(0.7), p=2)
        ) / (B * F * T)

        # (c) Negative SI-SNR (in log domain)
        ref_norm = torch.div(
            torch.sum(ref_flat * est_flat, dim=-1, keepdim=True) * ref_flat,
            torch.sum(ref_flat.pow(2), dim=-1, keepdim=True) + 1e-12,
        )
        sisnr = torch.log10(torch.div(
            torch.sum(ref_norm.pow(2), dim=-1, keepdim=True),
            torch.sum((est_flat - ref_norm).pow(2), dim=-1, keepdim=True) + 1e-12,
        )).mean()
        loss_sisnr = -sisnr

        return self.w_mag * loss_mag + self.w_ri * loss_ri + self.w_sisnr * loss_sisnr


# =====================================================================
#  6. Time-domain L1 Loss
# =====================================================================
class TimeDomainL1Loss(nn.Module):
    """Simple time-domain L1 loss. """

    def forward(self, est: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        return F.l1_loss(est, ref)


# =====================================================================
#  Master Perceptual Audio Loss
# =====================================================================

# Pre-defined mode presets
# Each maps mode name → dict of default weights
_MODE_PRESETS: Dict[str, Dict[str, float]] = {
    # --- hybrid: SpecMagSisnr combo (reference "data_prediction_hybrid" / CRP loss) ---
    "hybrid": dict(w_hybrid=1.0, w_stft=0.0, w_mel=0.0, w_phase=0.0,
                   w_sisdr=0.0, w_l1=0.0),
    # --- mel: multi-scale mel + STFT (reference "data_prediction_mel") ---
    "mel": dict(w_hybrid=0.0, w_stft=1.0, w_mel=0.1, w_phase=0.0,
                w_sisdr=0.0, w_l1=0.0),
    # --- melphase: mel + STFT + phase (reference "data_prediction_melphase") ---
    "melphase": dict(w_hybrid=0.0, w_stft=1.0, w_mel=0.1, w_phase=0.01,
                     w_sisdr=0.0, w_l1=0.0),
    # --- stft: multi-scale STFT only ---
    "stft": dict(w_hybrid=0.0, w_stft=1.0, w_mel=0.0, w_phase=0.0,
                 w_sisdr=0.0, w_l1=0.0),
    # --- sisdr: SI-SDR only ---
    "sisdr": dict(w_hybrid=0.0, w_stft=0.0, w_mel=0.0, w_phase=0.0,
                  w_sisdr=1.0, w_l1=0.0),
    # --- full: everything enabled with balanced weights ---
    "full": dict(w_hybrid=1.0, w_stft=1.0, w_mel=0.1, w_phase=0.01,
                 w_sisdr=0.5, w_l1=0.001),
}


class PerceptualAudioLoss(nn.Module):
    """
    Master perceptual audio loss with selectable mode.

    Usage:
        loss_fn = PerceptualAudioLoss(mode="hybrid")
        loss, detail = loss_fn(y_hat, y_ref)   # both [B, 1, T]

    Modes:
        "hybrid"    → SpecMagSisnrLoss  (70·mag + 30·ri + sisnr)
        "mel"       → MultiScaleSTFT + 0.1·MelSpec(7 scales)
        "melphase"  → MultiScaleSTFT + 0.1·Mel + 0.01·Phase
        "stft"      → MultiScaleSTFT only
        "sisdr"     → SI-SDR only
        "full"      → All combined

    Args:
        mode:          preset name
        sample_rate:   audio sample rate
        **weight_overrides:  w_hybrid, w_stft, w_mel, w_phase, w_sisdr, w_l1
    """

    def __init__(self, mode: str = "hybrid", sample_rate: int = 16000,
                 **weight_overrides):
        super().__init__()
        if mode not in _MODE_PRESETS:
            raise ValueError(
                f"Unknown mode '{mode}'. Choose from: {list(_MODE_PRESETS.keys())}")

        weights = dict(_MODE_PRESETS[mode])
        weights.update({k: v for k, v in weight_overrides.items()
                        if k.startswith("w_") and v is not None})
        self.weights = weights
        self.mode = mode

        # Build only the sub-losses that have nonzero weight
        if weights["w_hybrid"] > 0:
            self.hybrid_loss = SpecMagSisnrLoss()
        if weights["w_stft"] > 0:
            self.stft_loss = MultiScaleSTFTLoss()
        if weights["w_mel"] > 0:
            self.mel_loss = MelSpectrogramLoss(sample_rate=sample_rate)
        if weights["w_phase"] > 0:
            self.phase_loss = PhaseLoss()
        if weights["w_sisdr"] > 0:
            self.sisdr_loss = SISDRLoss()
        if weights["w_l1"] > 0:
            self.l1_loss = TimeDomainL1Loss()

    def forward(self, est: torch.Tensor, ref: torch.Tensor):
        """
        Args:
            est: [B, 1, T] or [B, T] estimated waveform
            ref: [B, 1, T] or [B, T] reference waveform
        Returns:
            (total_loss, detail_dict)
            total_loss: scalar
            detail_dict: dict of individual loss values (detached)
        """
        if est.dim() == 2:
            est = est.unsqueeze(1)
        if ref.dim() == 2:
            ref = ref.unsqueeze(1)

        # Align lengths
        min_len = min(est.shape[-1], ref.shape[-1])
        est = est[..., :min_len]
        ref = ref[..., :min_len]

        w = self.weights
        total = torch.tensor(0.0, device=est.device)
        detail = {}

        if w["w_hybrid"] > 0:
            v = self.hybrid_loss(est, ref)
            total = total + w["w_hybrid"] * v
            detail["hybrid"] = v.detach()

        if w["w_stft"] > 0:
            v = self.stft_loss(est, ref)
            total = total + w["w_stft"] * v
            detail["stft"] = v.detach()

        if w["w_mel"] > 0:
            v = self.mel_loss(est, ref)
            total = total + w["w_mel"] * v
            detail["mel"] = v.detach()

        if w["w_phase"] > 0:
            v = self.phase_loss(est, ref)
            total = total + w["w_phase"] * v
            detail["phase"] = v.detach()

        if w["w_sisdr"] > 0:
            v = self.sisdr_loss(est, ref)
            total = total + w["w_sisdr"] * v
            detail["sisdr"] = v.detach()

        if w["w_l1"] > 0:
            v = self.l1_loss(est, ref)
            total = total + w["w_l1"] * v
            detail["l1"] = v.detach()

        return total, detail

    def extra_repr(self) -> str:
        parts = [f"mode={self.mode}"]
        for k, v in self.weights.items():
            if v > 0:
                parts.append(f"{k}={v}")
        return ", ".join(parts)


if __name__ == "__main__":
    B, T = 2, 16000
    est = torch.randn(B, 1, T)
    ref = torch.randn(B, 1, T)

    for mode in _MODE_PRESETS:
        loss_fn = PerceptualAudioLoss(mode=mode)
        total, detail = loss_fn(est, ref)
        detail_str = ", ".join(f"{k}={v:.4f}" for k, v in detail.items())
        print(f"[{mode:10s}]  total={total.item():.4f}  ({detail_str})")

    # Custom override
    loss_fn = PerceptualAudioLoss(mode="hybrid", w_sisdr=0.5)
    total, detail = loss_fn(est, ref)
    print(f"\n[hybrid+sisdr]  total={total.item():.4f}  ({detail})")
