# Melodia: Training-Free Music Editing Guided by Attention Probing in Diffusion Models (AAAI 2026)

[![arXiv](https://img.shields.io/badge/arXiv-2511.08252-b31b1b.svg)](https://arxiv.org/abs/2511.08252)
[![Python](https://img.shields.io/badge/Python-3.8%20to%203.11-3776ab.svg?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4.1-ee4c2c.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)


---
## Overview

[Melodia](https://doi.org/10.1609/aaai.v40i3.37204) is a training-free method for text-guided music editing. Given a source recording and a target prompt, Melodia can change the instrument, genre, or mood while preserving the original melody and rhythm. It requires no text description of the source recording.

<p align="center">
  <img src="assets/framework.png" width="100%" alt="Melodia editing pipeline with partial DDIM inversion and attention-based structure retention">
</p>

Our probing experiments on AudioLDM 2 showed that self-attention maps in layers 8-14 capture the temporal structure of music. Melodia uses this finding to guide editing in two stages:

1. **Partial DDIM inversion with an attention repository.** Melodia inverts the source audio using an empty prompt and stores the self-attention queries and keys from the selected layers at each step.
2. **Attention-based Structure Retention (ASR).** During denoising, Melodia reuses the source queries and keys at the corresponding step while keeping the target values. This guides the edit with the source timing while allowing the target prompt to change the sound.

## Setup

Run from the directory containing `edit.py`. Use a fresh environment, for example Python 3.10. For CUDA, install matching PyTorch and torchaudio 2.4.1 builds before the remaining packages.

```bash
python -m pip install -r requirements.txt
```

`edit.py` accepts `--model cvssp/audioldm2` (default) or a local Diffusers snapshot with the same U-Net layout. It uses FP16 on CUDA and FP32 on CPU. The pretrained backbone and model weights are maintained upstream.

## Edit one clip

Supply a source WAV and describe the desired sound. The editor automatically uses an empty prompt during inversion. Choose a new path for the output.

```bash
python edit.py --input source.wav --prompt "a peaceful music" --output edited.wav
```



| Option | Default | Meaning |
|---|---:|---|
| `--steps` | 200 | Number of steps in the full DDIM grid |
| `--t-start` | 1000 | Upper bound on the training time axis. Use a smaller value for partial inversion |
| `--cfg` | 5.5 | Target classifier-free guidance scale |
| `--seed` | 50 | PyTorch seed. The editor uses the VAE posterior mode and deterministic DDIM |

## Citation

If you use Melodia in your research, please cite our [AAAI 2026 paper](https://doi.org/10.1609/aaai.v40i3.37204).

```bibtex
@article{yang2026melodia,
  title   = {{Melodia}: Training-Free Music Editing Guided by Attention Probing in Diffusion Models},
  author  = {Yang, Yi and Li, Haowen and Li, Tianxiang and Cao, Boyu and Zhang, Xiaohan and Chen, Liqun and Liu, Qi},
  journal = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume  = {40},
  number  = {3},
  pages   = {2209--2217},
  year    = {2026},
  doi     = {10.1609/aaai.v40i3.37204}
}
```

## Acknowledgements

We thank the authors of the following projects for making their
code, pretrained models, and evaluation resources publicly available:

- [AudioLDM 2](https://github.com/haoheliu/AudioLDM2)
  and [Diffusers](https://github.com/huggingface/diffusers)
  for the pretrained audio diffusion model and its implementation.
- [AudioEditingCode](https://github.com/HilaManor/AudioEditingCode)
  for the diffusion inversion and audio editing baselines,
  evaluation tools, and MedleyMDPrompts dataset.
- [MusicMagus](https://github.com/ldzhangyx/MusicMagus)
  for its music editing implementation and subjective evaluation protocol.
- [AudioCraft](https://github.com/facebookresearch/audiocraft)
  for MusicGen and the chroma-based evaluation metric.
- [LAION-CLAP](https://github.com/LAION-AI/CLAP)
  for the pretrained audio-text representation model.

We also thank the creators of MedleyDB, ZoME-Bench,
Medley-solos-DB, and GTZAN for providing the datasets
used in our experiments.
