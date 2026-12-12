"""ECG-Scan (Pham et al. 2026, arXiv 2604.01526): frozen image encoder -> benchmark features. Run with its own venv:

    HF_HOME=third_party/baselines/ecgscan/hf_cache third_party/baselines/ecgscan/venv/bin/python \
        benchmarks/baselines/ecgscan_features.py [--check DIR]

Weights and model code: checkpoints/comparison_models/ECG-Scan (the released Hugging Face repo Manhph2211/ECG-Scan:
CLIP ViT-L/14 at 336 with LoRA on q/k/v/out, and a tanh projection of the CLS token; ``modeling_ecgscan.py`` read
2026-11-13, loaded with ``trust_remote_code`` from that local copy only).

Input: its native one, the uncut ECG-Image-Kit page. ``benchmarks/kit_images.py --whole`` draws
the same degraded pages as our image encoder's ``kitrgb`` set (same records, seeds, wrinkles and augmentation; CPSC2018
at 10 s, short records repeated), resized as its README's CLIPImageProcessor (openai/clip-vit-large-patch14-336)
does: short side to 336, PIL bicubic. Here the processor's remaining steps: centre crop 336 x 336, scale to [0, 1],
CLIP mean / std. ECG-Scan's own pages (paper, appendix) are the same kind: the kit's 3 x 4 layout of 2.5 s per lead
over a 10 s lead II strip, 25 mm/s, 10 mm/mV, with geometric, noise and artefact augmentation.

Features, both written; the table keeps the one with the better mean validation AUROC (the rule used for D-BETA):
* ``ecgscan_proj``: the README's ``embeddings`` = tanh(Linear(CLS)), 768-d;
* ``ecgscan_patchmean``: the mean of the vision tower's output patch tokens (CLS left out), 1024-d, the rule every
  other model in the table follows (mean of its output tokens).

``--input``: two more inputs that show ECG-Scan the whole trace, for a fair comparison (the processor's centre crop
cuts ~14 % of the trace width, the start of leads I-III and the end of V4-V6). Every mode
reads the same stored pages and ends at the 336 x 336 the released ViT-L/14-336 takes (its position embeddings fix
it); the features get a suffix, and the table keeps the best of all of them on validation:
* ``crop`` (default, no suffix): the processor as released, centre crop of the 434 x 336 page;
* ``squash``: the whole page resized to 336 x 336 (PIL bicubic), nothing cropped, header kept;
* ``trace``: our image encoder's trace box (``kit_images.py`` ``CROP``: the trace area, header left out) cut from the
  page, then resized to 336 x 336 (PIL bicubic).
"""

from __future__ import annotations

import argparse
import ast
import glob
import io
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import protocol  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

CHECKPOINT = os.path.join(protocol.REPO, "checkpoints", "comparison_models", "ECG-Scan")
DRAWN = os.path.join(protocol.REPO, "benchmarks", "drawn")
SIZE = 336
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)   # CLIPImageProcessor, openai/clip-vit-large-patch14-336
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
INPUTS = ("crop", "squash", "trace")
# The trace box of our image encoder's pages, read from kit_images.py (it runs in the kit's environment, so it is not
# imported): (top, bottom, left, right) as fractions of the page.
with open(os.path.join(protocol.REPO, "benchmarks", "kit_images.py")) as f:
    CROP = ast.literal_eval(re.search(r"^CROP = (\([^)]*\))", f.read(), re.M).group(1))


def pixels(data: bytes, mode: str = "crop") -> np.ndarray:
    """A stored page (short side already 336, PIL bicubic) -> 336 x 336 by ``mode`` (see top), normalised, [3, 336, 336]."""
    image = Image.open(io.BytesIO(data)).convert("RGB")
    if mode == "squash":
        image = image.resize((SIZE, SIZE), Image.BICUBIC)
    elif mode == "trace":
        w, h = image.size
        box = (round(CROP[2] * w), round(CROP[0] * h), round(CROP[3] * w), round(CROP[1] * h))   # left, top, right, bottom
        image = image.crop(box).resize((SIZE, SIZE), Image.BICUBIC)
    page = np.asarray(image, dtype=np.float32) / 255.0
    if mode == "crop":
        h, w = page.shape[:2]
        top, left = (h - SIZE) // 2, (w - SIZE) // 2      # transformers' center_crop
        page = page[top : top + SIZE, left : left + SIZE]
    return ((page - MEAN) / STD).transpose(2, 0, 1).copy()


class Pages(Dataset):
    """``<prefix>.webp`` + ``.webp.index.npy`` (kit_images.py's blob); item ``i`` = stored page ``positions[i]``."""

    def __init__(self, prefix: str, positions: np.ndarray, mode: str = "crop") -> None:
        self.prefix, self.positions, self.blob, self.mode = prefix, positions, None, mode
        self.index = np.load(prefix + ".webp.index.npy")

    def __len__(self) -> int:
        return len(self.positions)

    def __getitem__(self, i: int) -> torch.Tensor:
        if self.blob is None:   # opened in each loader worker
            self.blob = np.memmap(self.prefix + ".webp", dtype=np.uint8, mode="r")
        offset, length = self.index[self.positions[i]]
        return torch.from_numpy(pixels(bytes(self.blob[offset : offset + length]), self.mode))


def load_model(device: torch.device):
    from transformers import AutoModel
    model, info = AutoModel.from_pretrained(CHECKPOINT, trust_remote_code=True, local_files_only=True,
                                            output_loading_info=True)
    problems = {k: v for k, v in info.items() if v}
    if problems:
        raise SystemExit(f"ECG-Scan checkpoint does not match its model code: {problems}")
    return model.float().to(device).eval()


def encode(model, loader: DataLoader, device: torch.device):
    proj, patch = [], []
    with torch.no_grad():
        for x in loader:
            out = model(x.to(device), return_patch_embeddings=True)
            proj.append(out.embeddings.float().cpu().numpy())
            patch.append(out.patch_embeddings.float().mean(dim=1).cpu().numpy())
    return np.concatenate(proj), np.concatenate(patch)


def stats(name: str, x: np.ndarray) -> str:
    return (f"{name} {x.shape}: |x| > 0.99 {np.mean(np.abs(x) > 0.99):.1%}, "
            f"dims with sd < 0.01 {np.mean(x.std(axis=0) < 0.01):.1%}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", default=None, metavar="DIR",
                        help="smoke test: encode every page of the whole-page sets in DIR, print shapes, save nothing")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--input", choices=INPUTS, default="crop", help="page -> 336 x 336 (see top)")
    args = parser.parse_args()
    suffix = "" if args.input == "crop" else f"_{args.input}"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(device)
    print(f"ECG-Scan loaded on {device}: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters", flush=True)

    if args.check:
        for prefix in sorted(glob.glob(os.path.join(args.check, "*_whole336*.webp"))):
            prefix = prefix[:-5]
            n = len(np.load(prefix + ".webp.index.npy"))
            proj, patch = encode(model, DataLoader(Pages(prefix, np.arange(n), args.input), batch_size=2), device)
            print(stats("proj", proj), "|", stats("patch mean", patch))
        return

    out = {"proj": {}, "patchmean": {}}
    for dataset in protocol.DATASETS:
        rows, _ = protocol.records(cpsc_full=True)[dataset]
        found = glob.glob(os.path.join(DRAWN, f"{dataset}_kitrgb_whole336.npy.rows.npy")) + \
            glob.glob(os.path.join(DRAWN, f"{dataset}_kitrgb_whole336_repeat.npy.rows.npy"))
        if len(found) != 1:
            raise SystemExit(f"{dataset}: expected one whole-page set (kit_images.py --whole), found {found}")
        drawn = np.load(found[0])
        where = {int(r): i for i, r in enumerate(drawn)}
        missing = [int(r) for r in rows if int(r) not in where]
        if missing:
            raise SystemExit(f"{dataset}: {len(missing)} benchmark records have no page, e.g. {missing[:5]}")
        positions = np.array([where[int(r)] for r in rows])
        loader = DataLoader(Pages(found[0][: -len(".npy.rows.npy")], positions, args.input), batch_size=args.batch_size,
                            num_workers=args.workers, pin_memory=device.type == "cuda")
        proj, patch = encode(model, loader, device)
        out["proj"][dataset], out["patchmean"][dataset] = (rows, proj), (rows, patch)
        print(f"{dataset}: {stats('proj', proj)} | {stats('patch mean', patch)}", flush=True)
    page = {"crop": "whole kit pages, centre crop", "squash": "whole kit pages squashed to 336 x 336",
            "trace": "trace box of the kit pages, resized to 336 x 336"}[args.input]
    print("->", protocol.save(f"ecgscan_proj{suffix}", f"ECG-Scan (released weights, {page}, README tanh projection of CLS)",
                              out["proj"]))
    print("->", protocol.save(f"ecgscan_patchmean{suffix}", f"ECG-Scan (released weights, {page}, mean output patch token)",
                              out["patchmean"]))


if __name__ == "__main__":
    main()
