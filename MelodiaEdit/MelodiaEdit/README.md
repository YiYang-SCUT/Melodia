# MelodiaEdit

**MelodiaEdit** is a benchmark dataset for **text-guided music editing**, designed to
evaluate how well a model can edit a source music clip into a target description
covering different **instruments**, **moods**, and **musical styles**.

The dataset contains **180 source audio clips** organized into 5 subsets that span
both **synthesized** and **real-world** recordings. Each source clip is paired with
**one origin prompt** and a list of **edited prompts** describing the desired
target edits, forming a one-to-many editing benchmark.

## Statistics

| Subset                          | #Samples | #Categories | Edits per sample | Edit pairs |
| ------------------------------- | -------: | ----------: | ---------------: | ---------: |
| `Generated_Instrument_Dataset`  |       32 |          16 |               15 |        480 |
| `Generated_Mood_Dataset`        |       40 |           8 |                7 |        280 |
| `Generated_Style_Dataset`       |       33 |          11 |               10 |        330 |
| `Real_Instrument_Dataset`       |       35 |           7 |               15 |        525 |
| `Real_Style_Dataset`            |       40 |           7 |               10 |        400 |
| **Total**                       |  **180** |             |                  |  **2,015** |

## Directory Structure

```
MelodiaEdit/
├── README.md
├── LICENSE
├── Generated_Instrument_Dataset/
│   ├── accordion_01/
│   │   ├── audio.wav        # source audio
│   │   └── prompt.json      # origin & edited prompts
│   ├── accordion_02/
│   ├── bass_01/
│   └── ...
├── Generated_Mood_Dataset/
│   ├── energetic_01/ ... energetic_05/
│   ├── happy_01/    ... happy_05/
│   └── ...
├── Generated_Style_Dataset/
│   ├── blues_01/ ... blues_03/
│   └── ...
├── Real_Instrument_Dataset/
│   ├── clarinet_01/ ... clarinet_05/
│   └── ...
└── Real_Style_Dataset/
    ├── blues_01/ ... blues_07/
    ├── classical_01/ ... classical_07/
    ├── country_01/ ... country_03/
    ├── jazz_01/ ... jazz_06/
    ├── metal_01/ ... metal_06/
    ├── reggae_01/ ... reggae_06/
    └── rock_01/  ... rock_05/
```

Each sample directory contains exactly **two files**:

- `audio.wav` — the source music clip (mono / stereo as recorded; original sample rate is preserved).
- `prompt.json` — describes the editing task for this sample.

## `prompt.json` Format

```json
{
  "origin_prompt": "a solo accordion music",
  "edited_prompts": [
    "a solo bass music",
    "a solo clarinet music",
    "a solo drum music",
    "a solo erhu music",
    "a solo flute music",
    "a solo guitar music",
    "a solo hihat music",
    "a solo organ music",
    "a solo piano music",
    "a solo saxophone music",
    "a solo taiko music",
    "a solo trombone music",
    "a solo trumpet music",
    "a solo tuba music",
    "a solo violin music"
  ]
}
```

| Field            | Type             | Description                                                                                |
| ---------------- | ---------------- | ------------------------------------------------------------------------------------------ |
| `origin_prompt`  | `str`            | Text description of the source audio (`audio.wav`).                                        |
| `edited_prompts` | `list[str]`      | Target text prompts. Each one defines a separate "source → target" editing instance.       |

The prompts use the following templates per subset:

| Subset                          | Template                |
| ------------------------------- | ----------------------- |
| `Generated_Instrument_Dataset`  | `a solo {X} music`      |
| `Real_Instrument_Dataset`       | `a solo {X} music`      |
| `Generated_Mood_Dataset`        | `a {X} music`           |
| `Generated_Style_Dataset`       | `a typical {X} music`   |
| `Real_Style_Dataset`            | `a typical {X} music`   |

For each sample, `edited_prompts` covers **all categories in that subset's category pool except the source category** — this gives a complete one-vs-rest editing benchmark.

### Category Pools

- **Instrument** (16): `accordion`, `bass`, `clarinet`, `drum`, `erhu`, `flute`, `guitar`, `hihat`, `organ`, `piano`, `saxophone`, `taiko`, `trombone`, `trumpet`, `tuba`, `violin`.
- **Mood** (8): `energetic`, `happy`, `peaceful`, `romantic`, `sad`, `sneaky`, `tense`, `upbeat`.
- **Style** (11): `blues`, `classical`, `country`, `electronic`, `folk`, `funk`, `jazz`, `metal`, `punk`, `reggae`, `rock`.

## Usage Example

```python
import json
from pathlib import Path
import soundfile as sf

root = Path("MelodiaEdit")

for subset_dir in sorted(root.iterdir()):
    if not subset_dir.is_dir():
        continue
    for sample_dir in sorted(subset_dir.iterdir()):
        wav_path = sample_dir / "audio.wav"
        prm_path = sample_dir / "prompt.json"
        if not (wav_path.exists() and prm_path.exists()):
            continue

        audio, sr = sf.read(wav_path)
        with open(prm_path) as f:
            prm = json.load(f)

        for edited_prompt in prm["edited_prompts"]:
            # Run your music editing model:
            #   y = model.edit(audio, sr,
            #                  src_prompt=prm["origin_prompt"],
            #                  tgt_prompt=edited_prompt)
            ...
```

## License

This dataset is released under the **Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)** license.
See the [LICENSE](LICENSE) file for full text. In short:

- ✅ You may share and adapt the data for **non-commercial** research / academic use.
- ✅ You must give **appropriate credit** by citing this dataset.
- ❌ **Commercial use is not permitted.**