#!/usr/bin/env python3
"""
hybrid_rag_compliance.py
========================
Hybrid RAG + Compliance Verification pipeline.

Step 1: RAG classifies using retrieved similar examples (k=3 or k=5)
Step 2: LLM verifies whether predicted label's definition is satisfied
Step 3: If compliance score < threshold → re-generate with stronger
        definition emphasis in the prompt
Step 4: Report accuracy, weighted F1, and compliance improvement

Novel contribution: shows whether post-hoc compliance verification
can fix the accuracy-compliance gap that RAG alone doesn't address.

Author: Shubham Gupta
Advisor: Prof. Qunhua Li
"""

import sys
import os
import json
import re
import random
import argparse
import time
from pathlib import Path

import pandas as pd
import numpy as np
import torch
from sklearn.metrics import f1_score, accuracy_score
from sklearn.metrics.pairwise import cosine_similarity

CODE_DIR = Path(__file__).parent
sys.path.insert(0, str(CODE_DIR))

from codebook_utils import load_model, load_tokenizer, load_codebook, make_prompt, call_llm, parse_answers
from paths import RESULTS_DIR, TRAIN_DEV_TEST_DIR, PREDICTIONS_DIR

random.seed(42)
np.random.seed(42)

MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.2"
QUANTIZATION = "4"
COMPLIANCE_THRESHOLD = 0.5
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


# ============================================================================
# STEP 1: RAG RETRIEVAL (reuse existing pipeline)
# ============================================================================

def build_embedding_index(train_df, embedding_model_name=EMBEDDING_MODEL, cache_path=None):
    """Build or load embedding index for training documents."""
    from sentence_transformers import SentenceTransformer

    if cache_path and os.path.exists(cache_path):
        print(f"Loading cached embeddings from {cache_path}")
        data = np.load(cache_path, allow_pickle=True)
        embed_model = SentenceTransformer(embedding_model_name)
        return data['embeddings'], embed_model

    print(f"Embedding {len(train_df)} training docs...")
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

    return embeddings, embed_model


def retrieve_similar(query_text, train_embeddings, train_df, embed_model, k=3):
    """Find k most similar training documents."""
    query_emb = embed_model.encode([query_text], normalize_embeddings=True)
    sims = cosine_similarity(query_emb, train_embeddings)[0]
    top_k = np.argsort(sims)[-k:][::-1]

    return [
        {'text': train_df.iloc[idx]['text'],
         'label': train_df.iloc[idx]['label'],
         'similarity': float(sims[idx])}
        for idx in top_k
    ]


def rag_classify(text, train_embeddings, train_df, embed_model,
                 model, tokenizer, codebook_text, label_names, k=3):
    """Classify using RAG — retrieve + generate."""
    retrieved = retrieve_similar(text, train_embeddings, train_df, embed_model, k=k)

    examples_str = "\n\nSimilar labeled examples:\n"
    for i, ex in enumerate(retrieved, 1):
        ex_text = ex['text'][:400] + "..." if len(ex['text']) > 400 else ex['text']
        examples_str += f"\nExample {i} (Label: {ex['label']}):\n{ex_text}\n"

    label_list_str = ", ".join(label_names)
    system_message = (
        f"You are a research assistant classifying political events.\n\n"
        f"{codebook_text}\n\n"
        f"{examples_str}\n\n"
        f"Based on the codebook definitions and examples above, classify the "
        f"following text into exactly ONE of: {label_list_str}\n"
        f"Output ONLY the label name."
    )
    user_message = f"Text: {text[:500]}\n\nLabel:"

    try:
        prompt = make_prompt(tokenizer, system_message, user_message)
    except Exception:
        prompt = f"[INST] {system_message}\n\n{user_message} [/INST]"

    raw = call_llm(prompt, model, tokenizer, max_new_tokens=20)
    raw_upper = raw.strip().upper()

    for label in label_names:
        if raw_upper.startswith(label) or raw_upper == label:
            return label
    for label in label_names:
        if label in raw_upper:
            return label
    return "NON_COMPLIANT"


# ============================================================================
# STEP 2: COMPLIANCE VERIFICATION
# ============================================================================

def verify_compliance(text, predicted_label, definition, model, tokenizer):
    """
    Ask LLM to score how well the article satisfies the predicted
    label's definition.

    Returns:
        score (float): 0.0 to 1.0
        explanation (str): one sentence
    """
    system_message = (
        "You are a political science expert. Evaluate strictly whether "
        "a news article satisfies a category definition."
    )
    user_message = (
        f"Does this article satisfy the definition of '{predicted_label}'?\n\n"
        f"Definition: {definition}\n\n"
        f"Article: {text[:500]}\n\n"
        f"Respond in exactly this format:\n"
        f"Score: [0.0 to 1.0]\n"
        f"Explanation: [one sentence]"
    )

    try:
        prompt = make_prompt(tokenizer, system_message, user_message)
    except Exception:
        prompt = f"[INST] {system_message}\n\n{user_message} [/INST]"

    raw = call_llm(prompt, model, tokenizer, max_new_tokens=80)

    score = 0.5
    explanation = "Could not parse"

    try:
        score_match = re.search(r'Score:\s*([0-9.]+)', raw)
        if score_match:
            score = max(0.0, min(1.0, float(score_match.group(1))))
        exp_match = re.search(r'Explanation:\s*(.+)', raw, re.DOTALL)
        if exp_match:
            explanation = exp_match.group(1).strip()[:200]
    except Exception:
        pass

    return score, explanation


# ============================================================================
# STEP 3: COMPLIANCE-AWARE RE-GENERATION
# When compliance score is low, re-generate with stronger definition emphasis
# ============================================================================

def definition_focused_classify(text, predicted_label, definition,
                                  codebook_text, label_names,
                                  model, tokenizer):
    """
    Re-classify with stronger emphasis on checking definition elements.
    Used when initial RAG prediction fails compliance check.
    """
    label_list_str = ", ".join(label_names)

    system_message = (
        f"You are a strict political science classifier. "
        f"You MUST check every element of the definition before classifying.\n\n"
        f"{codebook_text}\n\n"
        f"IMPORTANT: The initial classification was '{predicted_label}' but "
        f"it may not satisfy the definition. Re-examine carefully.\n\n"
        f"For '{predicted_label}', the definition requires: {definition}\n\n"
        f"Check: does the article satisfy ALL elements of this definition? "
        f"If not, choose a different category.\n\n"
        f"Classify into exactly ONE of: {label_list_str}\n"
        f"Output ONLY the label name."
    )
    user_message = f"Text: {text[:500]}\n\nLabel:"

    try:
        prompt = make_prompt(tokenizer, system_message, user_message)
    except Exception:
        prompt = f"[INST] {system_message}\n\n{user_message} [/INST]"

    raw = call_llm(prompt, model, tokenizer, max_new_tokens=20)
    raw_upper = raw.strip().upper()

    for label in label_names:
        if raw_upper.startswith(label) or raw_upper == label:
            return label
    for label in label_names:
        if label in raw_upper:
            return label
    return predicted_label  # fall back to original if re-gen fails


# ============================================================================
# MAIN PIPELINE
# ============================================================================

def main(args):
    print("=" * 80)
    print("HYBRID RAG + COMPLIANCE VERIFICATION")
    print(f"Dataset: {args.dataset} | k={args.k} | threshold={COMPLIANCE_THRESHOLD}")
    print("=" * 80)

    dataset = args.dataset
    OUTPUT_DIR = RESULTS_DIR / f"hybrid_rag_compliance_{dataset}"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load data
    print(f"\nLoading {dataset} data...")
    train_df = pd.read_csv(TRAIN_DEV_TEST_DIR / f"{dataset}_train.csv")
    test_df = pd.read_csv(TRAIN_DEV_TEST_DIR / f"{dataset}_dev.csv")
    if args.max_examples:
        test_df = test_df.head(args.max_examples)
    print(f"Train: {len(train_df)} | Test: {len(test_df)}")

    # Load codebook
    codebook_list, instruction_dict, _ = load_codebook(dataset)
    label_names = [c['Label'] for c in codebook_list]
    codebook_dict = {c['Label']: c['Definition'] for c in codebook_list}
    codebook_text = "\n".join([
        f"{c['Label']}: {c['Definition']}" for c in codebook_list
    ])
    print(f"Categories: {len(label_names)}")

    # Load model
    print(f"\nLoading {MODEL_NAME}...")
    model = load_model(MODEL_NAME, quantization=QUANTIZATION)
    tokenizer = load_tokenizer(MODEL_NAME)
    print("Model loaded.")

    # Build embeddings
    cache_path = str(OUTPUT_DIR / "train_embeddings.npz")
    train_embeddings, embed_model = build_embedding_index(
        train_df, EMBEDDING_MODEL, cache_path
    )

    # ========================================================================
    # RUN PIPELINE: RAG → Compliance Check → Re-generate if needed
    # ========================================================================
    print(f"\nRunning Hybrid RAG + Compliance pipeline on {len(test_df)} examples...")
    print(f"Compliance threshold: {COMPLIANCE_THRESHOLD}")
    print("-" * 60)

    results = []
    compliance_triggered = 0
    compliance_improved = 0

    for i, (_, row) in enumerate(test_df.iterrows()):
        text = row['text']
        true_label = row['label']

        # Step 1: RAG classification
        rag_pred = rag_classify(
            text, train_embeddings, train_df, embed_model,
            model, tokenizer, codebook_text, label_names, k=args.k
        )

        final_pred = rag_pred
        compliance_score = None
        explanation = None
        regenerated = False

        # Step 2: Compliance verification (only for valid predictions)
        if rag_pred in codebook_dict:
            definition = codebook_dict[rag_pred]
            compliance_score, explanation = verify_compliance(
                text, rag_pred, definition, model, tokenizer
            )

            # Step 3: Re-generate if compliance is low
            if compliance_score < COMPLIANCE_THRESHOLD:
                compliance_triggered += 1
                new_pred = definition_focused_classify(
                    text, rag_pred, definition,
                    codebook_text, label_names,
                    model, tokenizer
                )

                if new_pred != rag_pred:
                    final_pred = new_pred
                    regenerated = True
                    if new_pred == true_label and rag_pred != true_label:
                        compliance_improved += 1

        results.append({
            "true": true_label,
            "rag_pred": rag_pred,
            "final_pred": final_pred,
            "compliance_score": compliance_score,
            "explanation": explanation,
            "regenerated": regenerated,
            "rag_correct": rag_pred == true_label,
            "final_correct": final_pred == true_label,
        })

        if (i + 1) % 10 == 0:
            print(f"  [{i+1}/{len(test_df)}] "
                  f"Compliance triggered: {compliance_triggered} | "
                  f"Improved: {compliance_improved}")

    # ========================================================================
    # COMPUTE METRICS
    # ========================================================================
    print("\n" + "=" * 80)
    print("RESULTS")
    print("=" * 80)

    y_true = [r['true'] for r in results]
    y_rag = [r['rag_pred'] for r in results if r['rag_pred'] != "NON_COMPLIANT"]
    y_final = [r['final_pred'] for r in results if r['final_pred'] != "NON_COMPLIANT"]

    # RAG only metrics
    valid_rag = [(r['true'], r['rag_pred']) for r in results if r['rag_pred'] != "NON_COMPLIANT"]
    if valid_rag:
        yt_rag, yp_rag = zip(*valid_rag)
        rag_acc = accuracy_score(yt_rag, yp_rag)
        rag_wf1 = f1_score(yt_rag, yp_rag, average='weighted', zero_division=0)
    else:
        rag_acc = rag_wf1 = 0.0

    # Hybrid (RAG + compliance) metrics
    valid_final = [(r['true'], r['final_pred']) for r in results if r['final_pred'] != "NON_COMPLIANT"]
    if valid_final:
        yt_final, yp_final = zip(*valid_final)
        final_acc = accuracy_score(yt_final, yp_final)
        final_wf1 = f1_score(yt_final, yp_final, average='weighted', zero_division=0)
    else:
        final_acc = final_wf1 = 0.0

    print(f"\nRAG only (k={args.k}):")
    print(f"  Accuracy:    {rag_acc:.4f}")
    print(f"  Weighted F1: {rag_wf1:.4f}")

    print(f"\nHybrid RAG + Compliance:")
    print(f"  Accuracy:    {final_acc:.4f} ({final_acc - rag_acc:+.4f})")
    print(f"  Weighted F1: {final_wf1:.4f} ({final_wf1 - rag_wf1:+.4f})")

    print(f"\nCompliance verification stats:")
    print(f"  Triggered: {compliance_triggered}/{len(results)} predictions")
    print(f"  Improved:  {compliance_improved} predictions corrected by re-generation")

    # Sample violation examples for paper
    violations = [r for r in results if r['compliance_score'] is not None
                  and r['compliance_score'] < COMPLIANCE_THRESHOLD]
    print(f"\nSample compliance violations (for paper):")
    for v in violations[:3]:
        print(f"  RAG: {v['rag_pred']} → Final: {v['final_pred']} | "
              f"Score: {v['compliance_score']:.2f} | {v['explanation'][:80]}")

    # Save results
    output = {
        "experiment": f"Hybrid RAG + Compliance — {dataset.upper()}",
        "config": {
            "model": MODEL_NAME,
            "dataset": dataset,
            "k": args.k,
            "compliance_threshold": COMPLIANCE_THRESHOLD,
            "embedding_model": EMBEDDING_MODEL,
            "test_examples": len(results),
        },
        "rag_only": {
            "accuracy": rag_acc,
            "weighted_f1": rag_wf1,
        },
        "hybrid_rag_compliance": {
            "accuracy": final_acc,
            "weighted_f1": final_wf1,
        },
        "deltas": {
            "accuracy": final_acc - rag_acc,
            "weighted_f1": final_wf1 - rag_wf1,
        },
        "compliance_stats": {
            "triggered": compliance_triggered,
            "improved": compliance_improved,
            "trigger_rate": compliance_triggered / max(len(results), 1),
            "improvement_rate": compliance_improved / max(compliance_triggered, 1),
        },
        "violation_examples": [
            {
                "rag_pred": v['rag_pred'],
                "final_pred": v['final_pred'],
                "true_label": v['true'],
                "compliance_score": v['compliance_score'],
                "explanation": v['explanation'],
            }
            for v in violations[:10]
        ],
        "key_finding": (
            "Hybrid RAG + compliance verification improved accuracy"
            if final_acc > rag_acc
            else "Hybrid RAG + compliance did not improve over RAG alone"
        )
    }

    results_file = OUTPUT_DIR / f"hybrid_rag_compliance_k{args.k}_results.json"
    with open(results_file, 'w') as f:
        json.dump(output, f, indent=2)

    print(f"\n✓ Results saved to {results_file}")
    print("\n" + "=" * 80)
    print("COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="ccc",
                        choices=["ccc", "bfrs", "manifestos"])
    parser.add_argument("--k", type=int, default=3,
                        help="Number of RAG examples to retrieve")
    parser.add_argument("--max-examples", type=int, default=50,
                        help="Max dev examples to evaluate")
    args = parser.parse_args()
    main(args)
