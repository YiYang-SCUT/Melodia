"""The forward log-mel frontend used by Melodia for cvssp/audioldm2."""

import torch
import torch.nn.functional as F
import torchaudio
from librosa.filters import mel as mel_filter


SAMPLE_RATE = 16_000
N_FFT = 1024
HOP_LENGTH = 160


def wav_to_fbank(path):
    """Return [1, 1, frames, 64] log-mel features and the unpadded 16 kHz length."""
    samples, rate = torchaudio.load(str(path))
    # The experiments used the first channel for stereo sources.
    wave = torchaudio.functional.resample(samples[0], rate, SAMPLE_RATE)
    length = wave.numel()
    if length <= 100 or not torch.isfinite(wave).all():
        raise ValueError("Expected a finite, non-empty source waveform")
    wave = wave - wave.mean()
    wave = 0.5 * wave / (wave.abs().max() + 1e-8)

    # Preserve the original 1024-frame context per 10 s. Pad the time axis
    # to an integer number of VAE cells for arbitrary clip lengths.
    frames = int(length * 102.4 / SAMPLE_RATE)
    frames = max(32, (frames + 3) // 4 * 4)
    wave = F.pad(wave, (0, frames * HOP_LENGTH - length))
    spectrum = torch.stft(
        wave, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=N_FFT,
        window=torch.hann_window(N_FFT), center=True, pad_mode="reflect",
        return_complex=True,
    )
    basis = mel_filter(sr=SAMPLE_RATE, n_fft=N_FFT, n_mels=64, fmin=0, fmax=8000)
    mel = torch.from_numpy(basis) @ spectrum[:, :frames].abs()
    return mel.clamp_min(1e-5).log().T.contiguous()[None, None], length
