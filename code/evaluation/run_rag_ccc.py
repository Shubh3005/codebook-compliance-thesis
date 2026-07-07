"""
run_rag_ccc.py
==============
Week 2: RAG pipeline for CCC classification.
Retrieve similar labeled examples from training set, include them in prompt,
then classify with Mistral-7B. Compare weighted F1 against zero-shot baseline (0.6494).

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
from sklearn.metrics.pairwise import cosine_similarity

# Add the code directory to path so we can reuse H&K utilities
sys.path.insert(0, str(Path(__file__).parent))
from codebook_utils import load_model, load_tokenizer, load_codebook, make_prompt
from paths import TRAIN_DEV_TEST_DIR, CODEBOOK_DIR, RESULTS_DIR

ZERO_SHOT_BASELINE = 0.6494

CCC_LABELS = [
    "PROTEST", "RALLY", "DEMONSTRATION", "MARCH",
    "CARAVAN", "BICYCLE_RIDE", "DIRECT_ACTION", "COUNTER_PROTEST"
]


def build_embedding_index(train_df, embedding_model_name="all-MiniLM-L6-v2",
                          cache_path=None):
    """Embed all training documents. Cache for reuse."""
    from sentence_transformers import SentenceTransformer

    if cache_path and os.path.exists(cache_path):
        print(f"Loading cached embeddings from {cache_path}")
        data = np.load(cache_path, allow_pickle=True)
        embed_model = SentenceTransformer(embedding_model_name)
        return data['embeddings'], embed_model

    print(f"Embedding {len(train_df)} training docs with {embedding_model_name}...")
    embed_model = SentenceTransformer(embedding_model_name)
    embeddings = embed_model.encode(
        train_df['text'].tolist(),
        show_progress_bar=True,
        batch_size=32,
        normalize_embeddings=True
    )

    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        np.savez(cache_path, embeddings=embeddings)
        print(f"Cached to {cache_path}")

    return embeddings, embed_model


def retrieve_similar(query_text, train_embeddings, train_df, embed_model, k=3):
    """Find k most similar training documents to query."""
    query_emb = embed_model.encode([query_text], normalize_embeddings=True)
    sims = cosine_similarity(query_emb, train_embeddings)[0]
    top_k = np.argsort(sims)[-k:][::-1]

    examples = []
    for idx in top_k:
        examples.append({
            'text': train_df.iloc[idx]['text'],
            'label': train_df.iloc[idx]['label'],
            'similarity': float(sims[idx])
        })
    return examples


def build_rag_prompt(tokenizer, codebook_text, query_text, retrieved_examples):
    """Build prompt with codebook + retrieved examples + query."""
    examples_str = "\n\nHere are similar examples with their correct labels:\n"
    for i, ex in enumerate(retrieved_examples, 1):
        ex_text = ex['text'][:500] + "..." if len(ex['text']) > 500 else ex['text']
        examples_str += f"\nExample {i}:\nText: {ex_text}\nLabel: {ex['label']}\n"

    label_list = ", ".join(CCC_LABELS)

    system_message = (
        f"You are a research assistant classifying protest events.\n\n"
        f"{codebook_text}\n\n"
        f"{examples_str}\n\n"
        f"Based on the codebook and examples above, classify the following text "
        f"into exactly ONE of these categories: {label_list}\n"
        f"Output ONLY the label name, nothing else."
    )
    user_message = f"Text: {query_text}\n\nLabel:"

    try:
        prompt = make_prompt(tokenizer, system_message, user_message)
    except Exception:
        prompt = f"[INST] {system_message}\n\n{user_message} [/INST]"

    return prompt


def classify(model, tokenizer, prompt, max_new_tokens=20):
    """Run inference and return predicted label."""
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    new_tokens = outputs[0][inputs['input_ids'].shape[1]:]
    raw = tokenizer.decode(new_tokens, skip_special_tokens=True).strip().upper()

    for label in CCC_LABELS:
        if raw.startswith(label) or raw == label:
            return label
    for label in CCC_LABELS:
        if label in raw:
            return label
    return "NON_COMPLIANT"


def evaluate(y_true, y_pred, k, model_name):
    """Compute weighted F1, per-class F1, compare against baseline."""
    valid = [p != "NON_COMPLIANT" for p in y_pred]
    yt = [t for t, v in zip(y_true, valid) if v]
    yp = [p for p, v in zip(y_pred, valid) if v]

    n = len(y_true)
    nv = len(yt)

    print(f"\n{'='*60}")
    print(f"RAG RESULTS: CCC (k={k}, {model_name})")
    print(f"{'='*60}")
    print(f"Total: {n} | Compliant: {nv} ({nv/n:.1%})")

    if nv > 0:
        wf1 = f1_score(yt, yp, average='weighted', labels=CCC_LABELS, zero_division=0)
        print(f"\nWeighted F1 (RAG k={k}):  {wf1:.4f}")
        print(f"Weighted F1 (zero-shot):  {ZERO_SHOT_BASELINE:.4f}")
        print(f"Improvement:              {wf1 - ZERO_SHOT_BASELINE:+.4f}")
        print(f"\n{classification_report(yt, yp, labels=CCC_LABELS, zero_division=0)}")
        return wf1
    return 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default="mistralai/Mistral-7B-Instruct-v0.2")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--embedding-model", default="all-MiniLM-L6-v2")
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--split", default="dev")
    parser.add_argument("--output-dir", default=str(RESULTS_DIR / "rag_results"))
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load data
    train_df = pd.read_csv(TRAIN_DEV_TEST_DIR / "ccc_train.csv")
    dev_df = pd.read_csv(TRAIN_DEV_TEST_DIR / f"ccc_{args.split}.csv")
    if args.max_examples:
        dev_df = dev_df.head(args.max_examples)

    print(f"Train: {len(train_df)} | Dev: {len(dev_df)}")

    # Load codebook
    codebook_list, _, _ = load_codebook("ccc")
    codebook_text = "\n".join([str(c) for c in codebook_list])

    # Build embeddings
    cache_path = os.path.join(args.output_dir, "train_embeddings.npz")
    train_embeddings, embed_model = build_embedding_index(
        train_df, args.embedding_model, cache_path
    )

    # Load LLM
    print(f"\nLoading {args.model_name}...")
    model = load_model(args.model_name)
    tokenizer = load_tokenizer(args.model_name)

    # Run RAG
    print(f"\nRAG classification: k={args.k}, {len(dev_df)} examples...")
    y_true, y_pred = [], []
    t0 = time.time()

    for i, (_, row) in enumerate(dev_df.iterrows()):
        retrieved = retrieve_similar(
            row['text'], train_embeddings, train_df, embed_model, k=args.k
        )
        prompt = build_rag_prompt(tokenizer, codebook_text, row['text'], retrieved)
        pred = classify(model, tokenizer, prompt)
        y_true.append(row['label'])
        y_pred.append(pred)

        if (i + 1) % 10 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            rem = (len(dev_df) - i - 1) / rate
            print(f"  [{i+1}/{len(dev_df)}] {rate:.1f} ex/s, ~{rem/60:.0f}min left")

    # Evaluate
    wf1 = evaluate(y_true, y_pred, args.k, args.model_name)

    # Save
    results = {
        "model": args.model_name, "method": "RAG", "k": args.k,
        "embedding_model": args.embedding_model, "dataset": "CCC",
        "split": args.split, "n": len(dev_df),
        "weighted_f1": wf1, "baseline": ZERO_SHOT_BASELINE,
        "improvement": wf1 - ZERO_SHOT_BASELINE,
        "predictions": [{"true": t, "pred": p} for t, p in zip(y_true, y_pred)],
    }
    out = os.path.join(args.output_dir, f"rag_k{args.k}_results.json")
    with open(out, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
