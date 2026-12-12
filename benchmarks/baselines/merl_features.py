"""MERL (Liu et al., ICML 2024): frozen ResNet-18 ECG encoder -> benchmark features. Run with MERL's own venv:

    third_party/baselines/merl/venv/bin/python benchmarks/baselines/merl_features.py [--limit N]

Model code: MERL's repo (third_party/baselines/merl/repo, finetune/models/resnet1d.py), weights
checkpoints/comparison_models/MERL/res18_best_encoder.pth (the encoder behind MERL's published linear-probe row).
Input as MERL's finetune_dataset.py: 500 Hz, 10 s, 12 leads in the standard order, each record min-max scaled to
[0, 1] over all leads. Feature = the 512-d average pool that MERL's linear probe reads (before ``linear``).
CPSC2018: the benchmark's 5 s cut repeated to 10 s (MERL itself zero-pads).
``--lead-order mimic``: MERL's pretraining (pretrain/preprocess.ipynb) reads MIMIC-IV-ECG with
``wfdb.rdsamp`` in the files' order, aVF before aVL, without reordering; this swaps the benchmark's aVL and aVF
(positions 4 and 5) before the model -> ``merl_res18_mimicorder``. That is MERL's pretraining order, so MERL's table
row uses it (each model gets the lead order it was trained in); the standard-order run stays as a check.
"""

from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import protocol  # noqa: E402

sys.path.insert(0, os.path.join(protocol.REPO, "third_party", "baselines", "merl", "repo", "finetune"))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from models.resnet1d import ResNet18  # noqa: E402  (MERL's code)

CHECKPOINT = os.path.join(protocol.REPO, "checkpoints", "comparison_models", "MERL", "res18_best_encoder.pth")
MIMIC_ORDER = [0, 1, 2, 3, 5, 4, 6, 7, 8, 9, 10, 11]   # standard order -> MIMIC's (aVF before aVL)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="smoke test: the first N records of each dataset")
    parser.add_argument("--cpsc-full", action="store_true", help="CPSC2018 only, its full 10 s (shorter records repeated): the information a kit page holds -> <name>_cpsc10s")
    parser.add_argument("--lead-order", default="standard", choices=("standard", "mimic"),
                        help="mimic = swap aVL and aVF, the order of MIMIC-IV-ECG's files (MERL's pretraining data)")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    state = {k: v for k, v in state.items() if not k.startswith("linear.")}   # pretraining projection, not the encoder
    model = ResNet18(num_classes=1)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or set(missing) != {"linear.weight", "linear.bias"}:
        raise SystemExit(f"MERL checkpoint does not match ResNet18: missing {missing}, unexpected {unexpected}")
    model = model.to(device).eval()

    def encode(x: torch.Tensor) -> torch.Tensor:   # MERL's ResNet.forward up to the average pool
        out = torch.relu(model.bn1(model.conv1(x)))
        out = model.layer4(model.layer3(model.layer2(model.layer1(out))))
        return model.avgpool(out).flatten(1)

    features = {}
    for dataset in (["cpsc2018"] if args.cpsc_full else protocol.DATASETS):
        positions = np.arange(args.limit) if args.limit else None
        rows, xs = [], []
        for chunk, x in protocol.batches(dataset, args.batch_size, args.cpsc_full, positions=positions):
            if args.lead_order == "mimic":
                x = np.ascontiguousarray(x[:, MIMIC_ORDER])
            with torch.no_grad():
                xs.append(encode(torch.from_numpy(protocol.minmax(x)).to(device)).float().cpu().numpy())
            rows.append(chunk)
        features[dataset] = (np.concatenate(rows), np.concatenate(xs))
        print(f"{dataset}: {features[dataset][1].shape}", flush=True)
    order = "_mimicorder" if args.lead_order == "mimic" else ""
    name = "merl_res18" + order + ("_cpsc10s" if args.cpsc_full else "") + (f"_limit{args.limit}" if args.limit else "")
    print("->", protocol.save(name, "MERL ResNet-18 (released encoder, min-max input" + (", MIMIC lead order" if order else "") + ")",
                              features))


if __name__ == "__main__":
    main()
