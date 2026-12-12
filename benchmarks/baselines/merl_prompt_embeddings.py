"""MERL's zero-shot class embeddings, computed once with MERL's own text encoder (no ECG involved).

MERL (Liu et al., ICML 2024) scores a class by the cosine between the ECG embedding and the embedding of the class's
CKEPE prompt (third_party/baselines/merl/repo/zeroshot/CKEPE_prompt.json). The text side is MedCPT-Query-Encoder
(BERT-base) plus a projection, both fine-tuned during MERL's pretraining and stored in its full checkpoint
(``lm_model.*``, ``proj_t.*``). This script rebuilds exactly that (MERL's utils/zeroshot_val.py::get_class_emd and
utils_builder.py::ECGCLIP: lower-cased prompt, padded to 256 tokens, BERT pooler output -> proj_t -> L2 normalised)
and saves one unit vector per prompt. Only MedCPT's tokenizer and config are downloaded; every weight is MERL's.

Runs in third_party/baseline-venv (transformers 4.36.2, CPU), not in the project's .venv:

    third_party/baseline-venv/bin/python benchmarks/baselines/merl_prompt_embeddings.py
        -> third_party/baselines/merl/prompt_embeddings_<ckpt>.npz  (names [C], emb [C, 256])
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoTokenizer, BertModel

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MERL = os.path.join(ROOT, "third_party", "baselines", "merl")
TEXT_MODEL = "ncbi/MedCPT-Query-Encoder"   # MERL's zeroshot_config.yaml


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", default=os.path.join(ROOT, "checkpoints", "comparison_models", "MERL",
                                                             "res18_best_ckpt.pth"))   # moved from MERL/ 2026-11-13
    parser.add_argument("--prompts", default=os.path.join(MERL, "repo", "zeroshot", "CKEPE_prompt.json"))
    args = parser.parse_args()

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL)
    bert = BertModel(AutoConfig.from_pretrained(TEXT_MODEL))
    missing, unexpected = bert.load_state_dict(
        {k[len("lm_model."):]: v for k, v in state.items() if k.startswith("lm_model.")}, strict=False)
    if unexpected or [k for k in missing if "position_ids" not in k]:
        raise SystemExit(f"text encoder does not match MERL's checkpoint: missing {missing}, unexpected {unexpected}")
    hidden = state["proj_t.0.weight"].shape[0]
    proj_t = nn.Sequential(nn.Linear(768, hidden), nn.GELU(), nn.Linear(hidden, state["proj_t.2.weight"].shape[0]))
    proj_t.load_state_dict({k[len("proj_t."):]: v for k, v in state.items() if k.startswith("proj_t.")})
    bert.eval(), proj_t.eval()

    with open(args.prompts, "r", encoding="utf-8") as handle:
        prompts = json.load(handle)
    names, vectors = list(prompts), []
    with torch.no_grad():
        for name in names:
            tokens = tokenizer.batch_encode_plus([prompts[name].lower()], add_special_tokens=True, truncation=True,
                                                 max_length=256, padding="max_length", return_tensors="pt")
            emb = proj_t(bert(input_ids=tokens.input_ids, attention_mask=tokens.attention_mask).pooler_output)
            vectors.append(nn.functional.normalize(emb, dim=-1)[0].numpy())
    out = os.path.join(MERL, f"prompt_embeddings_{os.path.basename(args.checkpoint).replace('.pth', '')}.npz")
    np.savez(out, names=np.array(names), emb=np.stack(vectors).astype(np.float32))
    print(f"{len(names)} prompts -> {out}")


if __name__ == "__main__":
    main()
