"""Draw ECG pages with ECG-Image-Kit the way ECG-Scan does, for training and for testing (since 2026-11-09).

ECG-Scan (Pham et al. 2026, arXiv 2604.01526) renders MIMIC-IV-ECG with this kit during training, with "geometric
perturbations, noise and artifact injection, color and contrast variations, and grid style changes"; it gives no
settings. Its Figure 5 shows whole colour pages with the header, 3 x 4 leads of 2.5 s over a lead II strip, about
half of them wrinkled and / or rotated and the rest nearly clean. As close as the kit allows:

* the kit's 3 x 4 + lead II page at 100 dpi, in colour, with its header, standard grid and calibration pulse;
* its wrinkles and creases on a random half of the pages and its augmentation (rotation up to 5 degrees, noise,
  crop, colour temperature) on an independent random half, as its own ``--fully_random`` mode does (minus the
  handwritten text, which needs TensorFlow and spaCy and is not in ECG-Scan's figure);
* the page cut to the trace area with one fixed box (``CROP``, which leaves out the header) and resized to the
  encoder's 192 x 800, kept in colour (RGB, lossy WebP; ``datasets/meeti.py`` decodes it).

``--clean`` draws the same pages without wrinkles or augmentation (degradation cost = degraded - clean).
``--whole`` (the native input of ECG-Scan's released weights) keeps the same page uncut and resizes
it as ECG-Scan's CLIPImageProcessor does (short side to 336, PIL bicubic, the long side ``int(336 * long / short)``),
before its centre crop: ``<dataset>_kitrgb[_clean]_whole336[_repeat]``. Same records and seeds, so the same pages.

Runs in the kit's own environment (it pins old numpy / imgaug); resumable; one seed per record, so a page is the
same in every run:

    third_party/kit-venv/bin/python benchmarks/kit_images.py benchmark --dataset ptbxl [--clean]
        -> benchmarks/drawn/<dataset>_kitrgb[_clean]_192x800[_repeat].webp (+ .webp.index.npy, .npy.rows.npy);
           CPSC2018 at 10 s, its records shorter than 10 s repeated from the start (``_repeat``, 2026-11-10)
    third_party/kit-venv/bin/python benchmarks/kit_images.py training [--limit N]
        -> cache/kit_rgb/ (every MIMIC-IV-ECG record; read by datasets/meeti.py)
    python benchmarks/merl_linear_probe.py --image-checkpoint <ckpt> --layout kitrgb|kitrgb_clean --cpsc-full ...
    python pretrain/pretrain_image_jepa.py --image-cache-dir cache/kit_rgb --colour-jitter 1 ...
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import shutil
import sys
import tempfile
import time
import types
from multiprocessing import Pool

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KIT = os.path.join(REPO, "third_party", "ecg-image-kit", "codes", "ecg-image-generator")
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]   # cache order (constants.LEAD_ORDER)
SAMPLE_RATE = 500
SAMPLES = 5000     # 10 s at 500 Hz: every page
RESOLUTION = 100   # dpi of the kit's 11 x 8.5 in page (its default is 200; the cut is resized to 192 x 800 anyway)
ROTATE = 5         # degrees, the kit's documented example; its own default is 0
P_WRINKLES = P_AUGMENT = 0.5   # as the kit's --fully_random
QUALITY = 90       # lossy WebP
CROP = (0.339, 0.964, 0.040, 0.940)   # top, bottom, left, right as fractions of the page: the kit's trace area
WHOLE_SHORT = 336  # --whole: ECG-Scan's processor (openai/clip-vit-large-patch14-336) resizes the short side to 336
TODO, OK, MISSING = 0, 1, 2           # datasets/meeti.py status codes


def _setup() -> None:
    """Make the kit importable without its handwritten-text step (TensorFlow, spaCy); one thread per worker."""
    import cv2
    cv2.setNumThreads(0)   # OpenCV ignores OMP_NUM_THREADS: 12 workers ran ~40 threads and the CPU hit 95.8 C (2026-11-09)
    os.chdir(KIT)   # the kit opens Fonts/ and config.yaml relative to the working directory
    sys.path.insert(0, KIT)
    stub = types.ModuleType("HandwrittenText.generate")
    stub.get_handwritten = None
    sys.modules.setdefault("HandwrittenText", types.ModuleType("HandwrittenText"))
    sys.modules["HandwrittenText.generate"] = stub


def encode(pixels: np.ndarray) -> bytes:
    from PIL import Image
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, "WEBP", quality=QUALITY, method=4)
    return buffer.getvalue()


def draw(job) -> bytes:
    """One record -> its kit page, cut and resized, as WebP bytes."""
    cache, row, clean, size, seed, length, whole = job
    page = kit_page(cache, row, clean, seed, length, RESOLUTION)
    h, w = page.shape[:2]
    if whole:   # transformers' get_resize_output_image_size(shortest_edge=336) + PIL bicubic, as CLIPImageProcessor
        from PIL import Image
        short, long = min(h, w), max(h, w)
        new = (WHOLE_SHORT, int(WHOLE_SHORT * long / short))
        height, width = new if h <= w else new[::-1]
        return encode(np.asarray(Image.fromarray(page).resize((width, height), resample=Image.BICUBIC, reducing_gap=None)))
    import cv2
    cut = page[round(CROP[0] * h) : round(CROP[1] * h), round(CROP[2] * w) : round(CROP[3] * w)]
    return encode(cv2.resize(cut, (size[1], size[0]), interpolation=cv2.INTER_AREA))


def draw_png(job) -> int:
    """One record -> its whole kit page at ``dpi``, as a lossless PNG file (the digitizers' input, see ``pages``)."""
    cache, row, clean, seed, length, dpi, path = job
    if not os.path.exists(path):
        import cv2
        page = kit_page(cache, row, clean, seed, length, dpi)
        cv2.imwrite(path + ".tmp.png", cv2.cvtColor(page, cv2.COLOR_RGB2BGR))
        os.replace(path + ".tmp.png", path)
    return row


def kit_page(cache: str, row: int, clean: bool, seed: int, length: int, dpi: int) -> np.ndarray:
    """One record -> the kit's whole page [H, W, 3] uint8 RGB (the same random choices at every ``dpi``)."""
    import cv2
    import wfdb
    from gen_ecg_image_from_data import get_parser, run_single_file

    signal = np.nan_to_num(np.asarray(np.load(cache, mmap_mode="r")[row], dtype=np.float64))   # [12, 5000] mV
    if length < signal.shape[1]:   # shorter than 10 s (the cache zero-pads): repeat it, as merl_linear_probe.py::CacheRows
        signal = np.tile(signal[:, :length], (1, -(-signal.shape[1] // length)))[:, : signal.shape[1]]
    choice = random.Random(seed)
    wrinkles, augment = (False, False) if clean else (choice.random() < P_WRINKLES, choice.random() < P_AUGMENT)
    work = tempfile.mkdtemp(prefix="kit_")
    try:
        wfdb.wrsamp("rec", fs=SAMPLE_RATE, units=["mV"] * 12, sig_name=LEADS, p_signal=signal.T, fmt=["16"] * 12, write_dir=work)
        options = ["-i", os.path.join(work, "rec.dat"), "-hea", os.path.join(work, "rec.hea"), "-o", work, "-st", "0",
                   "-se", str(seed), "--num_columns", "4", "--full_mode", "II", "--store_config", "2",
                   "-r", str(dpi), "--print_header"]
        options += ["--wrinkles"] * wrinkles + ["--augment", "-rot", str(ROTATE)] * augment
        random.seed(seed)
        np.random.seed(seed % (2 ** 32))
        run_single_file(get_parser().parse_args(options))
        page = sorted(f for f in os.listdir(work) if f.endswith(".png"))[0]
        return cv2.cvtColor(cv2.imread(os.path.join(work, page), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def draw_all(jobs, positions, blob_path: str, index_path: str, status_path: str, workers: int) -> int:
    """Draw ``jobs`` into an append-only blob; ``index[position] = (offset, length)``; resumable through ``status``."""
    index, status = np.load(index_path, mmap_mode="r+"), np.load(status_path, mmap_mode="r+")
    done = np.asarray(status) == OK
    end = int((index[done, 0] + index[done, 1]).max()) if done.any() else 0
    with open(blob_path, "ab") as blob:
        blob.truncate(end)   # bytes of an interrupted chunk
    todo = [i for i, p in enumerate(positions) if status[p] != OK]
    print(f"{int(done.sum()):,} stored, {len(todo):,} to draw -> {blob_path}", flush=True)
    start, pending = time.time(), []
    with Pool(workers, initializer=_setup) as pool, open(blob_path, "ab") as blob:
        for count, (i, data) in enumerate(zip(todo, pool.imap(draw, [jobs[i] for i in todo], chunksize=8)), start=1):
            index[positions[i]] = (end, len(data))
            blob.write(data)
            end += len(data)
            pending.append(positions[i])
            if count % 500 == 0 or count == len(todo):
                # bytes on disk first, then index, then status: a page is never marked OK before its bytes exist
                # (status is a memory map, so the kernel could write it back early; marks wait for the fsync).
                blob.flush()
                os.fsync(blob.fileno())
                index.flush()
                status[pending] = OK
                status.flush()
                pending.clear()
                rate = count / (time.time() - start)
                print(f"  {count:,}/{len(todo):,} | {rate:.1f} pages/s | {end / max(count, 1) / 1e3:.0f} kB/page | "
                      f"~{(len(todo) - count) / rate / 3600:.1f} h left", flush=True)
    return end


def new_array(path: str, shape, dtype, fill) -> None:
    if not os.path.exists(path):
        array = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)
        array[:] = fill
        array.flush()


def benchmark(args) -> None:
    """Every record of a benchmark dataset, CPSC2018 at 10 s.

    The records are those of the existing degraded kit set (``<dataset>_kitrgb_<size>[_repeat].npy.rows.npy``), or
    every cached record when no set exists yet (the first draw). Keep that file: it is the record list.
    Records shorter than 10 s (CPSC2018 only: 10 of 6,877) are repeated from their start to 10 s, and the set is
    named ``_repeat``: the same name and rule as ``merl_linear_probe.py::record_lengths``."""
    size = f"{args.height}x{args.width}"
    rows, lengths, repeat = benchmark_records(args, size)
    name = (f"{args.dataset}_kitrgb{'_clean' if args.clean else ''}_{f'whole{WHOLE_SHORT}' if args.whole else size}{repeat}"
            + (f"_first{args.limit}" if args.limit else ""))
    path = os.path.join(args.drawn_dir, name + ".npy")   # benchmarks/merl_linear_probe.py::StoredImages reads <name>.webp
    blob, index, status = path[:-4] + ".webp", path[:-4] + ".webp.index.npy", path[:-4] + ".partial.status.npy"
    if os.path.exists(path + ".rows.npy"):
        print(f"have {blob}")
        return
    new_array(index, (len(rows), 2), np.int64, 0)
    new_array(status, (len(rows),), np.uint8, TODO)
    cache = os.path.join(REPO, "cache", args.dataset, "signals.npy")
    jobs = [(cache, int(r), args.clean, (args.height, args.width), int(r), n, args.whole) for r, n in zip(rows, lengths)]   # seed = cache row
    draw_all(jobs, list(range(len(rows))), blob, index, status, args.workers)
    np.save(path + ".rows.npy", rows)   # written last: the set is complete
    os.remove(status)
    print(f"-> {blob}")


def benchmark_records(args, size: str):
    """(cache rows, samples of real signal per row, "_repeat" or "") of a benchmark dataset's page set (``--limit``)."""
    lists = [os.path.join(args.drawn_dir, f"{args.dataset}_{name}_{size}{tail}.npy.rows.npy")
             for name, tail in (("kitrgb", "_repeat"), ("kitrgb", ""))]
    found = [path for path in lists if os.path.exists(path)]
    if found:
        rows = np.load(found[0])
    else:   # a dataset never drawn before: every cached record
        with open(os.path.join(REPO, "cache", args.dataset, "index.json"), "r", encoding="utf-8") as handle:
            rows = np.arange(len(json.load(handle)["records"]), dtype=np.int64)
        print(f"no record list for {args.dataset}: drawing all {len(rows):,} cached records")
    if args.limit:
        rows = rows[: args.limit]
    with open(os.path.join(REPO, "cache", args.dataset, "index.json"), "r", encoding="utf-8") as handle:
        records = json.load(handle)["records"]   # row r of the cache = record r
    lengths = [min(int(records[r].get("raw_signal_length", SAMPLES)), SAMPLES) for r in rows]
    return rows, lengths, "_repeat" if min(lengths) < SAMPLES else ""


def pages(args) -> None:
    """Whole benchmark pages at ``--dpi`` as PNG files ``<dir>/<cache row>.png``, for the digitizers (2026-11-25).

    The same records and seeds as the ``kitrgb`` set (draw 1), so the same random degradation, drawn at the kit's
    default 200 dpi (11 x 8.5 in -> 2200 x 1700 px, the resolution of the 2024 PhysioNet Challenge pages the
    digitizers were trained on) instead of 100 dpi, uncut. Resumable (one file per page)."""
    rows, lengths, repeat = benchmark_records(args, f"{args.height}x{args.width}")
    name = f"{args.dataset}_kitrgb{'_clean' if args.clean else ''}_{args.dpi}dpi{repeat}" + (f"_first{args.limit}" if args.limit else "")
    out = os.path.join(args.drawn_dir, "pages", name)
    os.makedirs(out, exist_ok=True)
    cache = os.path.join(REPO, "cache", args.dataset, "signals.npy")
    jobs = [(cache, int(r), args.clean, int(r), n, args.dpi, os.path.join(out, f"{int(r)}.png")) for r, n in zip(rows, lengths)]
    jobs = [job for job in jobs if not os.path.exists(job[-1])]
    print(f"{len(rows) - len(jobs):,} stored, {len(jobs):,} to draw -> {out}", flush=True)
    start = time.time()
    with Pool(args.workers, initializer=_setup) as pool:
        for count, _ in enumerate(pool.imap_unordered(draw_png, jobs, chunksize=4), start=1):
            if count % 500 == 0 or count == len(jobs):
                rate = count / (time.time() - start)
                print(f"  {count:,}/{len(jobs):,} | {rate:.1f} pages/s | ~{(len(jobs) - count) / rate / 3600:.1f} h left", flush=True)


def training(args) -> None:
    """Every MIMIC-IV-ECG record (800,035) into an image cache, so the image encoder sees the teacher's whole corpus.

    Until 2026-12-04 only the 784,680 studies MEETI has an image of (``cache/meeti/image_status.npy`` == OK, which still
    lists them: the set every image run before that date trained on); the 15,355 others were drawn on 2026-12-04."""
    signals = os.path.join(REPO, "cache", "mimic", "signals.npy")
    num_rows = len(np.load(signals, mmap_mode="r"))
    rows = np.arange(num_rows)   # pages already stored are skipped by draw_all (resumable), so this draws only the new ones
    if args.limit:
        rows = rows[: args.limit]
    out = os.path.join(REPO, args.cache_dir)
    os.makedirs(out, exist_ok=True)
    blob, index, status = (os.path.join(out, f) for f in ("images.bin", "image_index.npy", "image_status.npy"))
    new_array(index, (num_rows, 2), np.int64, 0)
    new_array(status, (num_rows,), np.uint8, MISSING)
    marks = np.load(status, mmap_mode="r+")
    wanted = rows[marks[rows] != OK]
    marks[wanted] = TODO
    marks.flush()
    del marks
    jobs = [(signals, int(r), args.clean, (args.height, args.width), int(r), SAMPLES, False) for r in rows]   # MIMIC: all 10 s
    end = draw_all(jobs, rows.tolist(), blob, index, status, args.workers)
    stored = int((np.load(status) == OK).sum())
    with open(os.path.join(out, "images.json"), "w", encoding="utf-8") as handle:
        json.dump({"num_records": num_rows, "height": args.height, "width": args.width, "format": f"webp-q{QUALITY}-RGB",
                   "layout": "kitrgb_clean" if args.clean else "kitrgb", "drawn_from": "cache/mimic/signals.npy",
                   "drawn_by": "benchmarks/kit_images.py", "paired": stored, "missing": num_rows - stored, "bytes": end},
                  handle, indent=2)
    print(f"-> {stored:,} pages ({end / 1e9:.1f} GB) in {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw ECG pages with ECG-Image-Kit, ECG-Scan-style")
    parser.add_argument("target", choices=["benchmark", "training", "pages"])
    parser.add_argument("--dpi", type=int, default=200, help="pages only: resolution of the whole page")
    parser.add_argument("--dataset", choices=["ptbxl", "cpsc2018", "csn"], help="benchmark and pages only")
    parser.add_argument("--clean", action="store_true", help="no wrinkles or augmentation (the same pages otherwise)")
    parser.add_argument("--whole", action="store_true", help="benchmark only: the uncut page, resized for ECG-Scan (see top)")
    parser.add_argument("--limit", type=int, default=0, help="only the first N records (a trial; training: resumable later)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--height", type=int, default=192)
    parser.add_argument("--width", type=int, default=800)
    parser.add_argument("--drawn-dir", default=os.path.join(REPO, "benchmarks", "drawn"))
    parser.add_argument("--cache-dir", default="cache/kit_rgb", help="training only, relative to the repository")
    args = parser.parse_args()
    if args.target in ("benchmark", "pages"):
        if not args.dataset:
            parser.error(f"{args.target} needs --dataset")
        if args.target == "pages" and args.whole:
            parser.error("pages: whole pages at --dpi (no --whole)")
        benchmark(args) if args.target == "benchmark" else pages(args)
    elif args.whole:
        parser.error("--whole is for benchmark pages only (ECG-Scan's input)")
    elif args.clean:
        parser.error("--clean is for benchmark pages only (training pages are degraded the ECG-Scan way)")
    else:
        training(args)


if __name__ == "__main__":
    main()
