# Melodia: Training-Free Music Editing Guided by Attention Probing in Diffusion Models (AAAI 2026)

[![arXiv](https://img.shields.io/badge/arXiv-2511.08252-b31b1b.svg)](https://arxiv.org/abs/2511.08252)
[![Python](https://img.shields.io/badge/Python-3.8%20to%203.11-3776ab.svg?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4.1-ee4c2c.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)


---
## Overview

<p align="center">
  <img src="assets/framework.png" width="100%">
</p>


For the experiments reported in the Melodia paper, we used the DDIM inversion implementation from [HilaManor/AudioEditingCode](https://github.com/HilaManor/AudioEditingCode).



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
