"""Forward FLOPs of each probed encoder for ONE ECG, at the input our benchmark gives it (2026-11-17).

Counted with ``torch.utils.flop_counter.FlopCounterMode`` (matrix multiplies, convolutions and attention, with the
fused kernels switched off so the counter sees them; FLOPs = 2 x
multiply-accumulates; norms and activations are not counted, as is usual). Batch of 1, eval mode, fp32, CPU. The
count does not depend on the values, so the inputs are random tensors of the benchmark's shapes; HeartLang always
encodes its 256 padded QRS words, so its count is fixed too. Each baseline runs in its own venv, like its feature
script (``scripts/07_baselines.sh``), and reuses that script's model code:

    python benchmarks/baselines/flops.py ours_signal             # our venv; also ours_signal_stmt, ours_image, ours_image_stmt
    python benchmarks/baselines/flops.py ours_signal_stmt_ema    # statement head read through the EMA encoder (one encoder)
    third_party/baselines/merl/venv/bin/python benchmarks/baselines/flops.py merl
    (dbeta, melp, anyecg, heartlang, ecgscan likewise, with HF_HOME / HF_HUB_OFFLINE=1 as in the sbatch)

Prints one JSON line: model, feature, input shape, parameters of the modules that run, GFLOPs.
"""

from __future__ import annotations

import json
import os
import sys

import torch
from torch.utils.flop_counter import FlopCounterMode

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)


def ours(name: str):
    sys.path.insert(0, REPO)
    from model.image_jepa import load_image_jepa, load_signal_teacher
    cpu = torch.device("cpu")
    if name.startswith("ours_signal"):
        m = load_signal_teacher("checkpoints/mimic/best_mimic_jepa_block_v2_localglobal_w5_art_stmt_mask0.7_lr3e-4_"
                                "ep10.pt", cpu)     # main teacher since 2026-11-18 (same architecture as before)
        x = torch.randn(1, 12, 5000)
        if name == "ours_signal":
            return m, x, lambda x: m.extract_features(x, use_teacher=True).mean(dim=1), "target encoder, mean token"
        if name == "ours_signal_stmt_ema":   # the head read through the EMA encoder: one encoder runs (2026-11-23)
            def one(x):
                h = m.extract_features(x, use_teacher=True).mean(dim=1)
                return torch.cat([h, m.statement_head(h)], dim=-1)
            return m, x, one, "mean token + 187 statement logits, both from the EMA encoder"
        # statement scores: the head reads the context encoder's mean token, so the concat row runs both encoders
        return m, x, lambda x: torch.cat([m.extract_features(x, use_teacher=True).mean(dim=1), m.statement_head(
            m.extract_features(x, use_teacher=False).mean(dim=1))], dim=-1), "mean token + 187 statement logits"
    tag = os.environ.get("FLOPS_IMAGE_TAG", "kit_free_clip_stmt_nolab_pred8teacher_nomask_nomeas_allmimic")   # the released student
    m = load_image_jepa(f"checkpoints/meeti/best_image-jepa-{tag}.pt", cpu)
    x = torch.randint(0, 256, (1, m.cfg.data.image_height, m.cfg.data.image_width, 3), dtype=torch.uint8)  # kit page, HWC
    if name == "ours_image":
        return m.encoder, x, lambda x: m.encoder(x).mean(dim=1), "image encoder, mean patch token"
    head = m.teacher.statement_head
    recover = type(m).recover.__wrapped__        # recover() is @torch.no_grad(); the bare function lets main() count
    return m, x, lambda x: head(recover(m, x).latents.mean(dim=1)), "recover() + 187 statement logits (one pass)"


def baseline(name: str):
    cpu = torch.device("cpu")
    if name == "merl":
        from merl_features import ResNet18
        m = ResNet18(num_classes=1).eval()
        def f(x):
            out = torch.relu(m.bn1(m.conv1(x)))
            return m.avgpool(m.layer4(m.layer3(m.layer2(m.layer1(out))))).flatten(1)
        return m, torch.randn(1, 12, 5000), f, "ResNet18 to the average pool"
    if name == "dbeta":
        import dbeta_features as d
        from types import SimpleNamespace
        with open(os.path.join(d.REPO_DIR, "configs", "config.json"), encoding="utf-8") as handle:
            cfg = SimpleNamespace(**json.load(handle)["model"])
        m = d.DBETA(cfg)
        m.remove_pretraining_modules()
        m.eval()
        return m, torch.randn(1, 12, 5000), lambda x: d.mean_token_feats(m, x), "ECG encoder, mean token"
    if name == "melp":
        import melp_features as d
        m = d.load_model(cpu)
        return m, torch.rand(1, 12, 5000), lambda x: m.ext_ecg_emb(x), "ext_ecg_emb (its probe feature)"
    if name == "anyecg":
        import anyecgchat_features as d
        m = d.load_model(cpu)
        return m, torch.rand(1, 12, 1000) * 2 - 1, lambda x: m.encode(x)[:, 1:].mean(dim=1), "ViT, mean token (100 Hz)"
    if name == "heartlang":
        import heartlang_features as d
        m = d.load_model(cpu)
        words = torch.randn(1, d.MAX_LEN, d.TOKEN_LEN)
        leads = torch.randint(1, 13, (1, d.MAX_LEN))
        seconds = torch.randint(1, 11, (1, d.MAX_LEN))
        return m, words, lambda w: m(w, in_chan_matrix=leads, in_time_matrix=seconds, return_all_tokens=True)[:, 1:].mean(1), \
            "ST-ECGFormer over 256 QRS words, mean token"
    if name == "ecgscan":
        import ecgscan_features as d
        m = d.load_model(cpu)
        return m, torch.randn(1, 3, d.SIZE, d.SIZE), lambda x: m(x, return_patch_embeddings=True).embeddings, \
            "CLIP ViT-L/14 at 336 + LoRA, projection"
    # Added 2026-11-20. Each counts ONE ECG as its feature script encodes it: ST-MEM 3 crops, ECG-FM 2 segments.
    if name == "stmem":
        import stmem_features as d
        m = d.load_model(cpu)
        return m, torch.randn(3, 12, 2250), lambda x: m.forward_encoding(x).mean(dim=0, keepdim=True), \
            "ViT-B, forward_encoding of 3 crops of 9 s (250 Hz), averaged"
    if name == "ecgfm":
        import ecgfm_features as d
        m = d.load_model("ft", cpu)
        return m, torch.randn(2, 12, 2500), lambda x: d.encode(m, "ft", x).mean(dim=0, keepdim=True), \
            "wav2vec 2.0 encoder (fine-tuned checkpoint), 2 segments of 5 s, averaged"
    if name == "ecgfounder":
        import ecgfounder_features as d
        m = d.load_model(cpu)
        return m, torch.randn(1, 12, 5000), lambda x: m(x)[1], "Net1D, deep_features"
    if name == "ecgjepa":   # added 2026-12-06: Kim's ECG-JEPA, the multi-block checkpoint validation picked (random: same ViT-B)
        import ecgjepa_features as d
        m = d.load_model(d.CHECKPOINTS["ecgjepa_multiblock"], cpu)
        # CroPA masks attention scores but still computes the full 400 x 400 products, so all of them are counted
        return m, torch.randn(1, 8, d.SAMPLES), lambda x: m.representation(x), \
            "ViT-B (multi-block), representation(): mean of its 8 x 50 output tokens (8 leads, 250 Hz)"
    raise SystemExit(f"unknown model {name}")


# Parameters that run for the feature: only these modules of the whole checkpoint (None = the whole module).
RUNS = {"ours_signal": ("target_",), "ours_signal_stmt": ("target_", "patch_embed", "pos_embed", "context_encoder",
                                                           "enc_norm", "statement_head"),
        "dbeta": ("ecg_encoder.", "class_embedding")}


def main() -> None:
    # nn.TransformerEncoderLayer / MultiheadAttention switch to a fused native kernel in eval + no_grad, which the
    # counter cannot see (our encoder first read 0.008 GFLOPs); the plain path computes the same thing.
    torch.backends.mha.set_fastpath_enabled(False)
    name = sys.argv[1]
    module, x, forward, feature = ours(name) if name.startswith("ours") else baseline(name)
    module.eval()
    # Fused attention kernels (flash / CPU flash) are invisible to the counter too: the math backend spells attention
    # out as matmuls, so the QK^T and AV products are counted (the ViTs first read only their linear layers).
    from torch.nn.attention import SDPBackend, sdpa_kernel
    with torch.no_grad(), sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as counter:
        forward(x)
    if name.startswith("ours"):
        # parameters that run = those the feature depends on (a backward pass marks them; since 2026-11-19 -- the
        # whole-module count gave the image + statement row the signal teacher's weights, which do not run there)
        for p in module.parameters():       # checkpoints load frozen (and LoRA freezes the ViT): mark all
            p.requires_grad_(True)
        module.zero_grad(set_to_none=True)
        with sdpa_kernel(SDPBackend.MATH):
            forward(x).float().sum().backward()
        params = sum(p.numel() for p in module.parameters() if p.grad is not None)
    else:
        params = sum(p.numel() for n, p in module.named_parameters() if name not in RUNS or n.startswith(RUNS[name]))
    print(json.dumps({"model": name, "feature": feature, "input": list(x.shape), "params_M": round(params / 1e6, 2),
                      "GFLOPs": round(counter.get_total_flops() / 1e9, 3)}))


if __name__ == "__main__":
    main()
