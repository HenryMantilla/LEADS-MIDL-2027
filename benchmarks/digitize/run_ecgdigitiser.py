"""ECG-Digitiser (Krones et al. 2024, PhysioNet Challenge 2024 winner) on our kit pages -> [12, 5000] mV signals.

Runs in its own environment, from its repository (``third_party/baselines/ecgdigitiser``; commit e6f62aa, model M1 =
the winning entry, nnU-Net 2D fold 0, ``checkpoint_final.pth``):

    cd third_party/baselines/ecgdigitiser/repo
    ../venv/bin/python ../../../../benchmarks/digitize/run_ecgdigitiser.py --pages DIR --out FILE.npz [--variant ...]

Everything per page is the released ``src/run/digitize.py::run`` (its functions imported unchanged: Hough rotation,
``cut_binary``, ``vectorise``, the seconds-per-pixel rule, the +-10 mV guard), with two changes that do not alter what
it computes for a page:
* the nnU-Net model is loaded once (the release starts ``nnUNetv2_predict`` as a new process for every page, which
  reloads the 475 MB model; it also hard-codes ``-f all``, i.e. model M3);
* the mask is predicted in memory instead of through a temporary PNG (lossless both ways): the same
  ``NaturalImage2DIO`` array (1, 3, H, W), the same preprocessing, ``seg[0]`` as ``write_seg`` stores it.
The release's 2D model reads the RGB page as three slices of one channel and keeps the first slice's mask
(``write_seg`` saves ``seg[0]``). ``--variant first`` therefore runs the network on slice 0 only, after normalising all
three as released (2D predicts slices independently): the same mask, a third of the cost. ``first_notta`` also drops
nnU-Net's mirroring (4 passes -> 1): a speed variant, not the release.

One change of the output: the release writes each 2.5 s lead at the start of the 10 s record (its Challenge
format); here each lead goes where the page printed it (3 x 4 layout: column c -> 2.5 c s; lead II from the 10 s
strip). Samples a page does not show are NaN.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch

REPO = os.getcwd()
sys.path.insert(0, REPO)
from config import DATASET_NAME, FREQUENCY, LEAD_LABEL_MAPPING, LONG_SIGNAL_LENGTH_SEC, Y_SHIFT_RATIO  # noqa: E402
from src.run.digitize import cut_binary, get_rotation_angle, vectorise  # noqa: E402
from torchvision.io.image import read_image  # noqa: E402
from torchvision.transforms.functional import rotate  # noqa: E402

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]   # our cache order
COLUMN = {"I": 0, "II": 0, "III": 0, "aVR": 1, "aVL": 1, "aVF": 1, "V1": 2, "V2": 2, "V3": 2, "V4": 3, "V5": 3, "V6": 3}
SAMPLES = int(LONG_SIGNAL_LENGTH_SEC * FREQUENCY)   # 5000
SHORT = SAMPLES // 4                                 # 1250 = 2.5 s


def load_predictor(model_folder: str, fold: str, tta: bool):
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    predictor = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=tta,   # nnUNetv2_predict defaults
                                perform_everything_on_device=True, device=torch.device("cuda"), verbose=False,
                                verbose_preprocessing=False, allow_tqdm=False)
    folder = os.path.join(model_folder, "nnUNet_results", DATASET_NAME, "nnUNetTrainer__nnUNetPlans__2d")
    predictor.initialize_from_trained_model_folder(folder, (fold,), "checkpoint_final.pth")
    return predictor


def segment(predictor, image_rotated: torch.Tensor, first_only: bool) -> torch.Tensor:
    """The release's mask: ``read_image(<nnUNetv2_predict output PNG>)``, uint8 [1, H, W]."""
    from nnunetv2.inference.data_iterators import PreprocessAdapterFromNpy
    from nnunetv2.inference.export_prediction import convert_predicted_logits_to_segmentation_with_correct_shape
    array = image_rotated.numpy()[None].astype(np.float32)   # = NaturalImage2DIO.read_images of the RGB PNG
    adapter = PreprocessAdapterFromNpy([array], [None], [{"spacing": (999, 1, 1)}], [None], predictor.plans_manager,
                                       predictor.dataset_json, predictor.configuration_manager, 1, False)
    case = next(adapter)
    data = case["data"]
    if first_only:   # slices are predicted independently by the 2D network; only slice 0 is kept below
        part = predictor.predict_logits_from_preprocessed_data(data[:, :1]).cpu()
        logits = torch.zeros((part.shape[0], data.shape[1], *part.shape[2:]), dtype=part.dtype)
        logits[:, :1] = part
    else:
        logits = predictor.predict_logits_from_preprocessed_data(data).cpu()
    seg = convert_predicted_logits_to_segmentation_with_correct_shape(
        logits, predictor.plans_manager, predictor.configuration_manager, predictor.label_manager,
        case["data_properties"], return_probabilities=False)
    return torch.from_numpy(np.asarray(seg[0]).astype(np.uint8)[None])   # write_seg stores seg[0]


def digitize(predictor, path: str, first_only: bool):
    """One page -> ([12, 5000] float32 mV with NaN where nothing was found / printed, rotation angle, mask)."""
    image = read_image(path)[:3]
    rot_angle = get_rotation_angle(image.permute(1, 2, 0).numpy().astype(np.uint8))
    image_rotated = rotate(image, rot_angle)
    mask_to_use = segment(predictor, image_rotated, first_only)
    signal_masks_cropped, signal_positions_cropped, _ = cut_binary(mask_to_use, image_rotated)
    # --- as src/run/digitize.py::run ---
    x_pixel_list = [v.shape[2] for v in signal_masks_cropped.values() if v is not None]
    out = np.full((12, SAMPLES), np.nan, dtype=np.float32)
    if not x_pixel_list:
        return out, rot_angle, mask_to_use
    x_pixel_list_median = np.median(x_pixel_list)
    x_pixel_list_below_2x_median_mean = np.mean([v for v in x_pixel_list if v < 2 * x_pixel_list_median])
    sec_per_pixel = 2.5 / x_pixel_list_below_2x_median_mean
    mm_per_pixel = 25 * sec_per_pixel
    sec_per_pixel = mm_per_pixel / 25
    mV_per_pixel = mm_per_pixel / 10
    for lead, mask in signal_masks_cropped.items():
        if mask is None:
            continue
        signal = vectorise(image_rotated, mask, signal_positions_cropped[lead]["y1"], sec_per_pixel, mV_per_pixel,
                           Y_SHIFT_RATIO, lead).numpy()
        start = 0 if len(signal) >= SAMPLES else COLUMN[lead] * SHORT   # our change: where the page printed it
        out[LEADS.index(lead), start:start + len(signal)] = signal[:SAMPLES - start]
    if np.nanmax(out) > 10 or np.nanmin(out) < -10:   # the release's guard, over the leads it found
        low, high = np.nanmin(out), np.nanmax(out)
        out = (out - low) / (high - low) * 2 - 1
    return out, rot_angle, mask_to_use


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pages", required=True, help="folder of <cache row>.png pages (kit_images.py pages)")
    parser.add_argument("--out", required=True, help=".npz: rows, signals [n, 12, 5000] float16 mV (NaN = none), seconds")
    parser.add_argument("--model", default="models/M1")
    parser.add_argument("--fold", default="0", help="M1 ships fold_0")
    parser.add_argument("--variant", default="first", choices=["released", "first", "first_notta"])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--rows", default=None, help=".npy of cache rows to digitize (default: every page in --pages)")
    args = parser.parse_args()
    files = sorted((f for f in os.listdir(args.pages) if f.endswith(".png") and not f.endswith(".tmp.png")),
                   key=lambda f: int(f[:-4]))
    if args.rows:
        wanted = set(int(r) for r in np.load(args.rows))
        files = [f for f in files if int(f[:-4]) in wanted]
    if args.limit:
        files = files[: args.limit]
    predictor = load_predictor(args.model, args.fold, tta=args.variant != "first_notta")
    rows, signals, seconds, angles, masks = [], [], [], [], {}
    start = time.time()
    for count, name in enumerate(files, start=1):
        tick = time.time()
        try:
            signal, angle, mask = digitize(predictor, os.path.join(args.pages, name), args.variant != "released")
        except Exception as error:   # a page the pipeline cannot read stays all-NaN (counted as a failure)
            print(f"FAILED {name}: {error!r}", flush=True)
            signal, angle, mask = np.full((12, SAMPLES), np.nan, dtype=np.float32), np.nan, None
        torch.cuda.synchronize()
        rows.append(int(name[:-4]))
        signals.append(signal.astype(np.float16))
        seconds.append(time.time() - tick)
        angles.append(angle)
        if mask is not None and count <= 12:   # kept to compare variants pixel by pixel
            masks[f"mask_{name[:-4]}"] = mask.numpy()[0]
        if count % 50 == 0 or count == len(files):
            print(f"  {count}/{len(files)} | {np.mean(seconds):.2f} s/page | {time.time() - start:.0f} s", flush=True)
    np.savez_compressed(args.out, rows=np.array(rows), signals=np.stack(signals), seconds=np.array(seconds),
                        angles=np.array(angles, dtype=np.float64), variant=args.variant, **masks)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
