"""
run_rag_finetuned_ccc.py
========================
Combined experiment: RAG retrieval at inference time + LoRA fine-tuned model.
Reuses all retrieval logic from run_rag_ccc.py, replaces base model with PeftModel.

Usage:
  python run_rag_finetuned_ccc.py --lora-path <path> --k 5

Author: Shubham Gupta
Advisor: Prof. Qunhua Li
"""

import os
import sys
import json
import torch
import pandas as pd
import numpy as np
import argparse
import time
from pathlib import Path
from sklearn.metrics import classification_report, f1_score
from peft import PeftModel

sys.path.insert(0, str(Path(__file__).parent))
from codebook_utils import load_model, load_tokenizer, load_codebook, make_prompt
from paths import TRAIN_DEV_TEST_DIR, RESULTS_DIR

# Import retrieval helpers directly from run_rag_ccc
from run_rag_ccc import (
    build_embedding_index,
    retrieve_similar,
    build_rag_prompt,
    classify,
    CCC_LABELS,
)

ZERO_SHOT_BASELINE  = 0.6494
RAG_ONLY_BASELINE   = 0.7012  # RAG k=5, base model
FT_ONLY_BASELINE    = 0.6372  # LoRA FT, no RAG (50 dev examples)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name",      default="mistralai/Mistral-7B-Instruct-v0.2")
    parser.add_argument("--lora-path",       required=True,
                        help="Path to LoRA adapter directory (adapter_config.json etc.)")
    parser.add_argument("--k",               type=int, default=5)
    parser.add_argument("--embedding-model", default="all-MiniLM-L6-v2")
    parser.add_argument("--max-examples",    type=int, default=None)
    parser.add_argument("--split",           default="dev")
    parser.add_argument("--output-dir",      default=str(RESULTS_DIR / "rag_finetuned_results"))
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # ── Data ──────────────────────────────────────────────────────────────────
    train_df = pd.read_csv(TRAIN_DEV_TEST_DIR / "ccc_train.csv")
    dev_df   = pd.read_csv(TRAIN_DEV_TEST_DIR / f"ccc_{args.split}.csv")
    if args.max_examples:
        dev_df = dev_df.head(args.max_examples)

    print(f"Train: {len(train_df)} | Dev: {len(dev_df)}")

    # ── Codebook ──────────────────────────────────────────────────────────────
    codebook_list, _, _ = load_codebook("ccc")
    codebook_text = "\n".join([str(c) for c in codebook_list])

    # ── Embeddings (reuse cached if available) ────────────────────────────────
    cache_path = os.path.join(args.output_dir, "train_embeddings.npz")
    train_embeddings, embed_model = build_embedding_index(
        train_df, args.embedding_model, cache_path
    )

    # ── Fine-tuned model ──────────────────────────────────────────────────────
    print(f"\nLoading base model: {args.model_name} ...")
    base_model = load_model(args.model_name)
    tokenizer  = load_tokenizer(args.model_name)

    print(f"Loading LoRA adapter from: {args.lora_path} ...")
    model = PeftModel.from_pretrained(base_model, args.lora_path)
    model.eval()
    print("Fine-tuned model loaded. ✓")

    # ── RAG inference ─────────────────────────────────────────────────────────
    print(f"\nRAG+FT classification: k={args.k}, {len(dev_df)} examples...")
    y_true, y_pred = [], []
    t0 = time.time()

    for i, (_, row) in enumerate(dev_df.iterrows()):
        retrieved = retrieve_similar(
            row['text'], train_embeddings, train_df, embed_model, k=args.k
        )
        prompt = build_rag_prompt(tokenizer, codebook_text, row['text'], retrieved)
        pred   = classify(model, tokenizer, prompt)
        y_true.append(row['label'])
        y_pred.append(pred)

        if (i + 1) % 10 == 0:
            elapsed = time.time() - t0
            rate    = (i + 1) / elapsed
            rem     = (len(dev_df) - i - 1) / rate
            print(f"  [{i+1}/{len(dev_df)}] {rate:.1f} ex/s, ~{rem/60:.0f}min left")

    # ── Evaluate ──────────────────────────────────────────────────────────────
    valid  = [p != "NON_COMPLIANT" for p in y_pred]
    yt     = [t for t, v in zip(y_true,  valid) if v]
    yp     = [p for p, v in zip(y_pred,  valid) if v]
    n, nv  = len(y_true), len(yt)

    print(f"\n{'='*65}")
    print(f"RAG + FINE-TUNED RESULTS: CCC (k={args.k})")
    print(f"{'='*65}")
    print(f"Total: {n} | Compliant: {nv} ({nv/n:.1%})")

    wf1 = 0.0
    if nv > 0:
        wf1 = f1_score(yt, yp, average='weighted', labels=CCC_LABELS, zero_division=0)
        print(f"\nWeighted F1 (RAG+FT k={args.k}):  {wf1:.4f}")
        print(f"Weighted F1 (zero-shot baseline): {ZERO_SHOT_BASELINE:.4f}  Δ={wf1-ZERO_SHOT_BASELINE:+.4f}")
        print(f"Weighted F1 (RAG only k=5):       {RAG_ONLY_BASELINE:.4f}  Δ={wf1-RAG_ONLY_BASELINE:+.4f}")
        print(f"Weighted F1 (FT only):            {FT_ONLY_BASELINE:.4f}  Δ={wf1-FT_ONLY_BASELINE:+.4f}")
        print(f"\n{classification_report(yt, yp, labels=CCC_LABELS, zero_division=0)}")

    # ── Save ──────────────────────────────────────────────────────────────────
    results = {
        "model":           args.model_name,
        "lora_path":       args.lora_path,
        "method":          "RAG+FineTuned",
        "k":               args.k,
        "embedding_model": args.embedding_model,
        "dataset":         "CCC",
        "split":           args.split,
        "n":               n,
        "n_compliant":     nv,
        "weighted_f1":     wf1,
        "baselines": {
            "zero_shot": ZERO_SHOT_BASELINE,
            "rag_only":  RAG_ONLY_BASELINE,
            "ft_only":   FT_ONLY_BASELINE,
        },
        "deltas": {
            "vs_zero_shot": round(wf1 - ZERO_SHOT_BASELINE, 4),
            "vs_rag_only":  round(wf1 - RAG_ONLY_BASELINE,  4),
            "vs_ft_only":   round(wf1 - FT_ONLY_BASELINE,   4),
        },
        "predictions": [{"true": t, "pred": p} for t, p in zip(y_true, y_pred)],
    }
    out = os.path.join(args.output_dir, f"rag_ft_k{args.k}_results.json")
    with open(out, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
