"""AudioLDM2 model and projection bindings for Melodia."""

import math

import torch
from diffusers import AudioLDM2Pipeline, DDIMScheduler


def load_audioldm2(model="cvssp/audioldm2", device="cuda"):
    device = torch.device(device)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    pipe = AudioLDM2Pipeline.from_pretrained(model, torch_dtype=dtype)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    for module in pipe.components.values():
        if isinstance(module, torch.nn.Module):
            module.eval().requires_grad_(False)
    return pipe.to(device)


def _resolve_asr_projections(unet):
    """Bind the Q/K projections used by the fixed AudioLDM2 ASR method."""
    up_blocks = tuple(unet.up_blocks)
    layout = tuple(bool(getattr(block, "has_cross_attention", False)) for block in up_blocks)
    spec = ("CrossAttnUpBlock2D",) * 3 + ("UpBlock2D",)
    residual_depth = unet.config.layers_per_block
    if isinstance(residual_depth, int):
        residual_depth = (residual_depth,) * len(spec)
    if (
        tuple(unet.config.up_block_types) != spec
        or layout != (True, True, True, False)
        or tuple(residual_depth) != (2,) * len(spec)
    ):
        raise ValueError("Unsupported AudioLDM2 upsampling layout")

    groups = []
    for up_block, has_attention, depth in zip(up_blocks, layout, reversed(residual_depth)):
        if not has_attention:
            continue

        context_dims = tuple(up_block.cross_attention_dim)
        width = len(context_dims)
        if (
            context_dims != (None, 768, 1024)
            or len(up_block.resnets) != depth + 1
            or len(up_block.attentions) != len(up_block.resnets) * width
        ):
            raise ValueError("Unexpected AudioLDM2 attention block structure")

        for start in range(0, len(up_block.attentions), width):
            entries = up_block.attentions[start : start + width]
            if any(len(entry.transformer_blocks) != 1 for entry in entries):
                raise ValueError("Unexpected AudioLDM2 transformer structure")

            transformers = tuple(entry.transformer_blocks[0] for entry in entries)
            primary = tuple(transformer.attn1 for transformer in transformers)
            secondary = tuple(transformer.attn2 for transformer in transformers)
            if (
                any(attn is None or attn.is_cross_attention for attn in primary)
                or any(attn is None for attn in secondary)
                or tuple(attn.is_cross_attention for attn in secondary) != (False, True, True)
            ):
                raise ValueError("Unexpected AudioLDM2 attention ordering")
            groups.append((*primary, secondary[0]))

    projections = tuple(
        projection
        for group in groups[1:-1]
        for attention in group
        for projection in (attention.to_q, attention.to_k)
    )
    if not projections or len(set(projections)) != len(projections):
        raise ValueError("Invalid AudioLDM2 ASR projection bindings")
    return projections


def ddim_timesteps(pipe, steps, t_start=1000):
    """Configure the full DDIM grid once and return its active descending suffix."""
    scheduler = pipe.scheduler
    config = scheduler.config
    if config.prediction_type != "epsilon" or config.timestep_spacing != "leading":
        raise ValueError("Melodia expects the AudioLDM2 leading, epsilon DDIM schedule")
    if not 1 <= steps <= config.num_train_timesteps:
        raise ValueError("steps must be positive and within the training schedule")
    if not 0 <= t_start <= config.num_train_timesteps:
        raise ValueError("t_start is a threshold on the training time axis, from 0 to 1000")
    scheduler.set_timesteps(steps, device=pipe.device)
    ts = scheduler.timesteps
    if int(ts[0]) >= config.num_train_timesteps:
        raise ValueError("Too many steps for the scheduler's steps_offset")
    return ts[ts <= t_start]


def encode_prompt(pipe, prompt):
    """Keep CFG branch order identical during inversion and denoising."""
    text, mask, generated = pipe.encode_prompt(
        prompt=prompt, device=pipe.device, num_waveforms_per_prompt=1,
        do_classifier_free_guidance=True, negative_prompt="",
    )
    return dict(encoder_hidden_states=generated, encoder_hidden_states_1=text,
                encoder_attention_mask_1=mask, return_dict=False)


def predict_noise(pipe, latent, t, condition, cfg):
    if not math.isfinite(cfg):
        raise ValueError("CFG must be finite")
    x = pipe.scheduler.scale_model_input(torch.cat([latent, latent]), t)
    uncond, cond = pipe.unet(x, t, **condition)[0].chunk(2)
    return uncond + cfg * (cond - uncond)


def encode_latent(mel, vae):
    return vae.encode(mel).latent_dist.mode() * vae.config.scaling_factor


def decode_latent(latent, vae):
    return vae.decode(latent / vae.config.scaling_factor).sample
