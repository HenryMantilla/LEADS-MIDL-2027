<h1 align="center">LEADS</h1>

<p align="center">Signal and image encoders for 12-lead ECGs</p>

<p align="center">
  <a href="https://henrymantilla.github.io/MIDL-Page/"><img alt="Project page" src="https://img.shields.io/badge/Project-page-2b6cb0?logo=githubpages&logoColor=white"></a>
  <a href="https://huggingface.co/HenryM/LEADS"><img alt="Checkpoints on Hugging Face" src="https://img.shields.io/badge/Checkpoints-Hugging%20Face-ffcc4d?logo=huggingface&logoColor=black"></a>
</p>

## Installation

Needs [uv](https://docs.astral.sh/uv/) and, for training, one GPU.

```bash
git clone https://github.com/HenryMantilla/LEADS-MIDL-2027.git && cd LEADS-MIDL-2027
uv sync
scripts/setup_kit.sh      # ECG-Image-Kit, only needed to draw ECG pages
```

Run everything below from the repository root.

## Checkpoints

```bash
uv run hf download HenryM/LEADS --local-dir checkpoints
```

| Model | File in `checkpoints/` |
|---|---|
| Signal encoder | `mimic/best_mimic_jepa_block_v2_localglobal_w5_art_stmt_pred8_mask0.7_lr3e-4_ep10.pt` |
| Image encoder | `meeti/best_image-jepa-kit_free_clip_stmt_nolab_pred8teacher_nomask_nomeas_allmimic.pt` |

Keep the folder layout: the image encoder loads the signal encoder from `checkpoints/mimic/`.

## Inference

**Signal.** 10 s of 12-lead ECG at 500 Hz, in mV.

```python
import json, torch, wfdb
from constants import LEAD_ORDER
from datasets.common import normalize_torch
from model.image_jepa import load_signal_teacher

device = "cuda" if torch.cuda.is_available() else "cpu"
model = load_signal_teacher("checkpoints/mimic/best_mimic_jepa_block_v2_localglobal_w5_art_stmt_pred8_mask0.7_lr3e-4_ep10.pt", device)

record = wfdb.rdrecord("path/to/record")                                      # WFDB record, without extension
names = [name.upper() for name in record.sig_name]
ecg = record.p_signal[:5000, [names.index(lead.upper()) for lead in LEAD_ORDER]].T
x = normalize_torch(torch.tensor(ecg, dtype=torch.float32, device=device)[None], "center")   # [1, 12, 5000]

with torch.no_grad():
    embedding = model.extract_features(x).mean(dim=1)                         # [1, 256]
    scores = model.statement_head(embedding).sigmoid()[0]                     # 187 ECG statements

statements = json.load(open("checkpoints/statements.json"))["vocabulary"]
for i in scores.topk(5).indices:
    print(f"{scores[i]:.2f}  {statements[i]}")
```

**Image.** An ECG page cropped to the traces (3 x 4 leads plus a lead II strip).

```python
import numpy as np, torch
from PIL import Image
from model.image_jepa import load_image_jepa

device = "cuda" if torch.cuda.is_available() else "cpu"
model = load_image_jepa("checkpoints/meeti/best_image-jepa-kit_free_clip_stmt_nolab_pred8teacher_nomask_nomeas_allmimic.pt", device)

page = Image.open("path/to/page.png").convert("RGB").resize((800, 192))
x = torch.from_numpy(np.array(page))[None].to(device)                         # [1, 192, 800, 3], uint8

with torch.no_grad():
    embedding = model.encoder(x).mean(dim=1)                                  # [1, 768]
```

## Data

| Dataset | Used for | Variable |
|---|---|---|
| [MIMIC-IV-ECG 1.0](https://physionet.org/content/mimic-iv-ecg/1.0/) | pretraining | `MIMIC_ROOT` |
| [PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) | evaluation | `PTBXL_ROOT` |
| [CPSC2018](https://physionet.org/content/challenge-2020/1.0.2/) (folder that holds `cpsc_2018/`) | evaluation | `CPSC2018_ROOT` |
| [Chapman-Shaoxing-Ningbo 1.0.0](https://physionet.org/content/ecg-arrhythmia/1.0.0/) | evaluation | `CSN_ROOT` |

Download them, export the four variables, then:

```bash
scripts/00_get_merl_splits.sh     # benchmark splits
scripts/01_prepare_data.sh        # waveform caches (~105 GB)

# ECG pages, for the image encoder only
KIT=third_party/kit-venv/bin/python
for d in ptbxl cpsc2018 csn; do $KIT benchmarks/kit_images.py benchmark --dataset $d; done    # evaluation
$KIT benchmarks/kit_images.py training                                # pretraining (~40 GB, many hours on CPU)
```

To evaluate only, MIMIC-IV-ECG is not needed: skip the last line and replace `01_prepare_data.sh` with

```bash
uv run python -m datasets.prepare_ptbxl --root "$PTBXL_ROOT"
uv run python -m datasets.prepare_cpsc2018 --root "$CPSC2018_ROOT"
uv run python -m datasets.prepare_csn --root "$CSN_ROOT"
```

## Pretraining

```bash
scripts/03_train_teacher.sh 42 stmt     # signal encoder, ~1.5 h
scripts/05_train_image.sh 42 stmt       # image encoder, ~5 h (needs the signal encoder)
```

The arguments are the seed (paper: 42, 43, 44) and `stmt` or `nostmt` (with or without statement supervision).
Training logs to Weights & Biases; `export WANDB_MODE=disabled` turns it off.

## Evaluation

Linear probe of one checkpoint on all six tasks:

```bash
# signal encoder
uv run python benchmarks/merl_linear_probe.py --cpsc-full --seeds 42 43 44 --tag my_signal \
  --checkpoint checkpoints/mimic/best_mimic_jepa_block_v2_localglobal_w5_art_stmt_pred8_mask0.7_lr3e-4_ep10.pt \
  --statement-scores concat --statement-branch target

# image encoder
uv run python benchmarks/merl_linear_probe.py --cpsc-full --seeds 42 43 44 --tag my_image \
  --image-checkpoint checkpoints/meeti/best_image-jepa-kit_free_clip_stmt_nolab_pred8teacher_nomask_nomeas_allmimic.pt \
  --layout kitrgb --statement-scores concat
```

Results are written to `benchmarks/results/<tag>.md` and `.json`. `--tasks ptbxl_super` runs a single task.

`scripts/06_probe_ours.sh` runs every row of our benchmark tables. Scripts `07` to `12` run the released baselines,
dataset transfer, digitizers, signal recovery, compute and the noise ablation; usage is at the top of each file.
The baselines and digitizers need extra page sets from `scripts/02_draw_pages.sh` (~350 GB).

## Acknowledgements

The benchmark splits are from [MERL](https://github.com/cheliu-computation/MERL-ICML2024), the ECG pages are drawn with
[ECG-Image-Kit](https://github.com/alphanumericslab/ecg-image-kit), and the image encoder starts from OpenAI's
[CLIP](https://github.com/openai/CLIP) ViT-B/16.

<!-- Citation: fill in the title and authors, then move this block out of the comment.
## Citation

```bibtex
@misc{leads2027,
  title  = {TITLE},
  author = {LastName, FirstName and LastName, FirstName},
  year   = {2026},
  note   = {Submitted to Medical Imaging with Deep Learning (MIDL) 2027},
  url    = {https://github.com/HenryMantilla/LEADS-MIDL-2027}
}
```
-->

## License

[MIT](LICENSE). The datasets and the baselines keep their own licenses.
