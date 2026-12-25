"""Melodia: partial DDIM inversion and Attention-based Structure Retention."""

import argparse
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch
from scipy.io import wavfile
from tqdm import tqdm

from audio_utils import SAMPLE_RATE, wav_to_fbank
from my_audioldm2 import (
    _resolve_asr_projections, ddim_timesteps, decode_latent, encode_latent,
    encode_prompt, load_audioldm2, predict_noise,
)


class AttentionRepository:
    """Record and replay source Q/K for a single editing run."""

    def __init__(self, unet):
        self.projections = _resolve_asr_projections(unet)
        self.cache = {}

    def _projection_hook(self, projection, inputs, output):
        key = (self.t, projection)
        if self.recording:
            if key in self.cache:
                raise RuntimeError(f"Duplicate source projection at t={self.t}")
            self.cache[key] = output.detach().cpu()
            return None

        stored = self.cache.pop(key, None)
        if stored is None:
            raise RuntimeError(f"Missing source projection at t={self.t}")
        if stored.shape != output.shape:
            raise RuntimeError(f"Source and target shapes differ at t={self.t}")
        # Diffusers computes softmax(Q_src K_src^T / sqrt(d)) V_target.
        # Leave to_v, the output projection and all cross-attention untouched.
        return stored.to(output)

    @contextmanager
    def installed(self):
        with ExitStack() as handles:
            try:
                for projection in self.projections:
                    handle = projection.register_forward_hook(self._projection_hook)
                    handles.callback(handle.remove)
                yield
            finally:
                self.cache.clear()

    @contextmanager
    def step(self, timestep, *, recording):
        self.t = int(timestep)
        self.recording = recording
        before = len(self.cache)
        yield
        expected = len(self.projections) * (1 if recording else -1)
        if len(self.cache) - before != expected:
            raise RuntimeError(f"Incomplete attention coverage at t={self.t}")


def partial_ddim_inversion(pipe, z0, timesteps, repository, cfg):
    """Invert only the chosen DDIM suffix, in ascending order, with empty text."""
    source = encode_prompt(pipe, "")
    alpha = pipe.scheduler.alphas_cumprod.to(z0.device)
    previous = pipe.scheduler.final_alpha_cumprod.to(z0.device)
    z = z0
    for t in tqdm(timesteps.flip(0), desc="Inverting"):
        with repository.step(t, recording=True):
            epsilon = predict_noise(pipe, z, t, source, cfg)
        current = alpha[t]
        z_clean = (z - (1 - previous).sqrt() * epsilon) / previous.sqrt()
        z = current.sqrt() * z_clean + (1 - current).sqrt() * epsilon
        previous = current
    return z


def asr_reverse(pipe, latent, timesteps, repository, prompt, cfg):
    """Read the source Q/K at every matching reverse step, using target values."""
    target = encode_prompt(pipe, prompt)
    for t in tqdm(timesteps, desc="Editing"):
        with repository.step(t, recording=False):
            epsilon = predict_noise(pipe, latent, t, target, cfg)
        latent = pipe.scheduler.step(epsilon, t, latent, eta=0.0).prev_sample
    if repository.cache:
        raise RuntimeError("Unused projections after ASR")
    return latent


@torch.inference_mode()
def edit_latent(pipe, z0, prompt, *, steps=200, t_start=1000, cfg=5.5):
    timesteps = ddim_timesteps(pipe, steps, t_start)
    if not len(timesteps):
        return z0
    repository = AttentionRepository(pipe.unet)
    with repository.installed():
        z_start = partial_ddim_inversion(pipe, z0, timesteps, repository, cfg)
        return asr_reverse(pipe, z_start, timesteps, repository, prompt, cfg)


@torch.inference_mode()
def edit_audio(pipe, path, prompt, *, steps=200, t_start=1000, cfg=5.5):
    mel, length = wav_to_fbank(path)
    z0 = encode_latent(mel.to(device=pipe.device, dtype=pipe.vae.dtype), pipe.vae)
    edited = edit_latent(pipe, z0, prompt, steps=steps, t_start=t_start, cfg=cfg)
    spectrogram = decode_latent(edited, pipe.vae)
    audio = pipe.mel_spectrogram_to_waveform(spectrogram)[0, :length]
    if audio.numel() != length or not torch.isfinite(audio).all():
        raise RuntimeError("Invalid decoded waveform. Check the model and input length.")
    return audio.numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Source WAV")
    parser.add_argument("--prompt", required=True, help="Target text description")
    parser.add_argument("--output", type=Path, required=True, help="Destination WAV")
    parser.add_argument("--steps", type=int, default=200, help="Full DDIM grid size")
    parser.add_argument("--t-start", type=int, default=1000, help="Training time threshold (0..1000)")
    parser.add_argument("--cfg", type=float, default=5.5)
    parser.add_argument("--model", default="cvssp/audioldm2", help="Model ID or local snapshot")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=50)
    args = parser.parse_args()
    if not args.input.is_file() or not args.prompt.strip():
        parser.error("Provide an existing source file and a non-empty target prompt")
    if args.output.exists() or args.output.suffix.lower() != ".wav":
        parser.error("Choose a new .wav output path")
    torch.manual_seed(args.seed)
    pipe = load_audioldm2(args.model, args.device)
    audio = edit_audio(pipe, args.input, args.prompt, steps=args.steps,
                       t_start=args.t_start, cfg=args.cfg)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(args.output, SAMPLE_RATE, audio)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
