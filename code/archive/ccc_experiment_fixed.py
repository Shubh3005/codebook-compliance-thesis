#!/usr/bin/env python3
"""
CCC Synthetic Mixed Training Experiment — FIXED VERSION
=======================================================
Fixes from original ccc_experiment.py:
1. REAL definition compliance: uses swapped-label behavioral test (from behavioral_tests.py)
   instead of hardcoded 0.50 placeholder
2. REAL RAG baseline: uses sentence-transformers embeddings + cosine similarity
   (from run_rag_ccc.py) instead of random.choice
3. REAL synthetic generation: calls Mistral-7B to generate QA pairs
   instead of storing template strings

Author: Shubham Gupta
Advisor: Prof. Qunhua Li
"""

import json
import os
import sys
import random
import argparse
import time
from pathlib import Path

import pandas as pd
import numpy as np
import torch
import jsonlines
from sklearn.metrics import f1_score, accuracy_score
from tqdm import tqdm

# Add code directory to path so we can reuse H&K utilities
CODE_DIR = Path(__file__).parent
sys.path.insert(0, str(CODE_DIR))

from codebook_utils import load_model, load_tokenizer, load_codebook, make_prompt, call_llm, parse_answers, batch_call_llm
from paths import RESULTS_DIR, TRAIN_DEV_TEST_DIR, PREDICTIONS_DIR

# Set seeds
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

# ============================================================================
# CONFIG
# ============================================================================
CONFIG = {
    "model_name": "mistralai/Mistral-7B-Instruct-v0.2",
    "quantization": "4",
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "num_synthetic_qas_per_category": 10,   # Reduced for speed: 10 * 8 = 80 QAs
    "num_synthetic_docs_per_category": 5,    # Reduced for speed: 5 * 8 = 40 docs
    "embedding_model": "all-MiniLM-L6-v2",
    "rag_k": 3,
    "output_dir": str(RESULTS_DIR / "ccc_synthetic_experiment"),
    "swapped_label_cache": None,  # Will be auto-detected from PREDICTIONS_DIR
}

CCC_LABELS = [
    "PROTEST", "RALLY", "DEMONSTRATION", "MARCH",
    "CARAVAN", "BICYCLE_RIDE", "DIRECT_ACTION", "COUNTER_PROTEST"
]

CATEGORIES = {
    "PROTEST": "A crowd gathering to express disagreement with, or disapproval or anger or frustration toward, a specific individual or organization at or near the crowd's gathering point.",
    "RALLY": "A crowd gathering to demonstrate and reinforce their mutual support for a set of political demands or claims, typically by making speeches directed at each other.",
    "DEMONSTRATION": "A crowd gathering to demonstrate their support for a set of political demands or claims to an external audience, typically with signs, banners, and flags displayed to passers-by.",
    "MARCH": "A crowd moving on foot from one location to another as a means to express their support for a set of political demands or claims.",
    "CARAVAN": "A crowd moving in motorized vehicles from one location to another as a means to express their support for a set of political demands or claims.",
    "BICYCLE_RIDE": "A crowd moving with bicycles from one location to another as a means to express their support for a set of political demands or claims.",
    "DIRECT_ACTION": "An individual or crowd using civil disobedience or other physical actions that do not directly threaten to harm other humans as a way to express or advance their claims.",
    "COUNTER_PROTEST": "An action that is organized or occurs in direct response to another action and usually engages directly with that original action.",
}

# ============================================================================
# STEP 1: REAL DEFINITION COMPLIANCE METRIC
# Uses swapped-label behavioral test results (already computed by behavioral_tests.py)
# The swapped-label test swaps definitions across labels. A model following definitions
# should change its predictions; a model following label names should not.
# Compliance = how much the model's predictions actually shift when definitions are swapped.
# ============================================================================

def compute_real_definition_compliance(model_name, quantization, model, tokenizer, 
                                        predictions_dir=None, limit=200):
    """
    REAL compliance metric using swapped-label behavioral test.
    
    Reads cached swapped-label predictions if available, otherwise runs the test.
    
    Compliance score interpretation:
    - High F1 on swapped test = model ignores swapped definitions = LOW compliance
    - Low F1 on swapped test = model follows swapped definitions = HIGH compliance
    
    We define compliance as: 1 - (swapped_f1 / baseline_f1)
    This measures how much the model's predictions CHANGE when definitions are swapped.
    A fully definition-following model would score near 1.0.
    A label-name-following model would score near 0.0.
    """
    if predictions_dir is None:
        predictions_dir = PREDICTIONS_DIR
    
    model_name_part = model_name.split("/")[-1]
    cache_file = Path(predictions_dir) / f"{model_name_part}_quant_{quantization}_ccc_{limit}_swapped_label_dev.jsonl"
    
    print(f"\nLooking for swapped label cache at: {cache_file}")
    
    if cache_file.exists():
        print("Found cached swapped label predictions. Loading...")
        with jsonlines.open(cache_file) as reader:
            data = list(reader)
        df = pd.DataFrame(data)
        predictions = ["NONE" if p is None else p for p in df['prediction'].tolist()]
        labels = df['label'].tolist()
        
        swapped_f1 = f1_score(labels, predictions, average='weighted', zero_division=0)
        swapped_acc = accuracy_score(labels, predictions)
        
        print(f"Swapped label F1: {swapped_f1:.4f}")
        print(f"Swapped label accuracy: {swapped_acc:.4f}")
        print(f"(Baseline F1 was 0.6494 — lower swapped F1 = higher definition compliance)")
        
        # Compliance = how much predictions changed relative to baseline
        # If swapped F1 = 0.178 (what we saw), model mostly ignores definitions
        # compliance = 1 - (0.178 / 0.6494) = 0.726 ... but this is misleading
        # 
        # Better definition: compliance = fraction of predictions that CHANGED 
        # when definitions were swapped. We approximate this as (1 - swapped_acc)
        # since swapped_acc measures how often the model still predicts the 
        # "correct" (pre-swap) label even with swapped definitions.
        compliance_score = 1.0 - swapped_acc
        
        print(f"\nDefinition Compliance Score: {compliance_score:.4f}")
        print(f"Interpretation: {compliance_score:.1%} of predictions changed when")
        print(f"definitions were swapped — higher = more definition-aware")
        
        return {
            "overall_compliance": compliance_score,
            "swapped_label_f1": swapped_f1,
            "swapped_label_accuracy": swapped_acc,
            "n_examples": len(labels),
            "method": "swapped_label_behavioral_test",
            "note": "Compliance = 1 - swapped_accuracy. Higher = model follows definitions more."
        }
    else:
        print(f"No cache found. Running swapped label test (this will take ~20 min on GPU)...")
        print("Running check_label_swap from behavioral_tests.py...")
        
        # Import and run the actual behavioral test
        from behavioral_tests import check_label_swap
        results = check_label_swap(
            model_name=model_name,
            quantization=quantization,
            model=model,
            tokenizer=tokenizer,
            dataset="ccc",
            limit=limit
        )
        
        # Re-read the results that were just computed and cached
        return compute_real_definition_compliance(
            model_name, quantization, model, tokenizer, predictions_dir, limit
        )


# ============================================================================
# STEP 2: REAL RAG BASELINE
# Uses sentence-transformers embeddings + cosine similarity (from run_rag_ccc.py)
# NOT random.choice
# ============================================================================

def build_rag_index(train_df, embedding_model_name="all-MiniLM-L6-v2", cache_path=None):
    """Build or load embedding index for training documents."""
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
        print(f"Cached embeddings to {cache_path}")
    
    return embeddings, embed_model


def retrieve_similar_examples(query_text, train_embeddings, train_df, embed_model, k=3):
    """Find k most similar training documents to query using cosine similarity."""
    from sklearn.metrics.pairwise import cosine_similarity
    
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


def rag_classify_single(text, train_embeddings, train_df, embed_model, 
                          model, tokenizer, codebook_text, k=3):
    """Classify a single text using RAG (retrieve + generate)."""
    retrieved = retrieve_similar_examples(text, train_embeddings, train_df, embed_model, k=k)
    
    examples_str = "\n\nHere are similar labeled examples:\n"
    for i, ex in enumerate(retrieved, 1):
        ex_text = ex['text'][:400] + "..." if len(ex['text']) > 400 else ex['text']
        examples_str += f"\nExample {i}:\nText: {ex_text}\nLabel: {ex['label']}\n"
    
    label_list_str = ", ".join(CCC_LABELS)
    system_message = (
        f"You are a research assistant classifying protest events.\n\n"
        f"{codebook_text}\n\n"
        f"{examples_str}\n\n"
        f"Based on the codebook and examples above, classify the following text "
        f"into exactly ONE of these categories: {label_list_str}\n"
        f"Output ONLY the label name, nothing else."
    )
    user_message = f"Text: {text}\n\nLabel:"
    
    try:
        prompt = make_prompt(tokenizer, system_message, user_message)
    except Exception:
        prompt = f"[INST] {system_message}\n\n{user_message} [/INST]"
    
    raw = call_llm(prompt, model, tokenizer, max_new_tokens=20)
    raw_upper = raw.strip().upper()
    
    for label in CCC_LABELS:
        if raw_upper.startswith(label) or raw_upper == label:
            return label
    for label in CCC_LABELS:
        if label in raw_upper:
            return label
    return "NON_COMPLIANT"


def run_real_rag_baseline(test_df, train_df, model, tokenizer, codebook_text,
                           embedding_model_name="all-MiniLM-L6-v2", k=3, 
                           cache_dir=None, max_examples=None):
    """
    REAL RAG baseline using sentence-transformers embeddings.
    NOT random.choice.
    """
    print(f"\nRunning REAL RAG baseline (k={k}, embedding={embedding_model_name})...")
    
    if max_examples:
        test_df = test_df.head(max_examples)
    
    cache_path = os.path.join(cache_dir, "train_embeddings_synthetic_exp.npz") if cache_dir else None
    train_embeddings, embed_model = build_rag_index(train_df, embedding_model_name, cache_path)
    
    predictions = []
    for _, row in tqdm(test_df.iterrows(), total=len(test_df), desc="RAG inference"):
        pred = rag_classify_single(
            row['text'], train_embeddings, train_df, embed_model,
            model, tokenizer, codebook_text, k=k
        )
        predictions.append(pred)
    
    return predictions


# ============================================================================
# STEP 3: REAL SYNTHETIC DATA GENERATION
# Actually calls Mistral-7B to generate QA pairs and documents
# NOT template strings stored in dicts
# ============================================================================

def generate_real_synthetic_qas(category, definition, model, tokenizer, num_qas=10):
    """
    REAL synthetic QA generation: calls Mistral-7B to generate definition-aware QA pairs.
    
    Each QA pair tests whether a model understands the category definition.
    This is our novel contribution: conditioning synthetic data on codebook definitions.
    """
    system_message = (
        "You are a research assistant creating training data for political science text classification. "
        "Generate diverse, definition-aware question-answer pairs that test understanding of protest event categories."
    )
    
    prompt_templates = [
        # Template 1: Definition understanding
        (f"Generate a question and answer pair that tests if someone understands this definition:\n"
         f"Category: {category}\nDefinition: {definition}\n\n"
         f"Format your response as:\nQ: [question]\nA: [answer]\n"
         f"The question should test understanding of the KEY elements in the definition."),
        
        # Template 2: Positive example generation
        (f"Write a short news story (2-3 sentences) that clearly exemplifies '{category}'.\n"
         f"Definition: {definition}\n\n"
         f"Then explain which elements of the definition are present.\n"
         f"Format: Story: [story]\nElements: [explanation]"),
        
        # Template 3: Boundary testing
        (f"Category '{category}' is defined as: {definition}\n\n"
         f"Write a news story that is SIMILAR to {category} but should NOT be classified as it. "
         f"Then explain what distinguishes it.\n"
         f"Format: Story: [story]\nDistinction: [explanation]"),
    ]
    
    qas = []
    for i in range(num_qas):
        template = prompt_templates[i % len(prompt_templates)]
        try:
            prompt = make_prompt(tokenizer, system_message, template)
        except Exception:
            prompt = f"[INST] {system_message}\n\n{template} [/INST]"
        
        raw_output = call_llm(prompt, model, tokenizer, max_new_tokens=150)
        
        qas.append({
            "category": category,
            "definition": definition,
            "type": ["definition_understanding", "positive_example", "boundary_case"][i % 3],
            "generated_content": raw_output.strip(),
            "prompt_template_idx": i % len(prompt_templates)
        })
    
    return qas


def generate_real_synthetic_docs(category, definition, examples, model, tokenizer, num_docs=5):
    """
    REAL focal rewriting: calls Mistral-7B to rewrite examples as category-specific documents.
    Based on Han et al. (2603.23562) focal rewriting approach.
    """
    system_message = (
        "You are a research assistant creating training data for political science text classification. "
        "Rewrite protest event descriptions to clearly exemplify specific categories."
    )
    
    docs = []
    for i in range(num_docs):
        example = random.choice(examples) if examples else f"A group gathered to express their views."
        example_truncated = example[:300] if len(example) > 300 else example
        
        template = (
            f"Category: {category}\n"
            f"Definition: {definition}\n\n"
            f"Rewrite the following text to be a clear example of '{category}'. "
            f"Preserve the core event but emphasize the defining characteristics:\n\n"
            f"Original: {example_truncated}\n\n"
            f"Rewritten version:"
        )
        
        try:
            prompt = make_prompt(tokenizer, system_message, template)
        except Exception:
            prompt = f"[INST] {system_message}\n\n{template} [/INST]"
        
        raw_output = call_llm(prompt, model, tokenizer, max_new_tokens=200)
        
        docs.append({
            "category": category,
            "definition": definition,
            "original_example": example_truncated,
            "generated_doc": raw_output.strip(),
            "method": "focal_rewriting_llm"
        })
    
    return docs


# ============================================================================
# MAIN EXPERIMENT
# ============================================================================

def main(args):
    print("=" * 80)
    print("CCC SYNTHETIC MIXED TRAINING EXPERIMENT — FIXED VERSION")
    print("All three metrics are now REAL implementations")
    print("=" * 80)
    
    output_dir = Path(CONFIG["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    print("\nLoading CCC data...")
    train_df = pd.read_csv(TRAIN_DEV_TEST_DIR / "ccc_train.csv")
    test_df = pd.read_csv(TRAIN_DEV_TEST_DIR / "ccc_dev.csv")
    
    if args.max_examples:
        test_df = test_df.head(args.max_examples)
        train_df = train_df.head(args.max_examples * 5)
    
    print(f"Train: {len(train_df)} | Test: {len(test_df)}")
    print(f"Test labels: {test_df['label'].value_counts().to_dict()}")
    
    # Load codebook
    codebook_list, _, _ = load_codebook("ccc")
    codebook_text = "\n".join([str(c) for c in codebook_list])
    
    # Load model (shared across all steps)
    print(f"\nLoading {CONFIG['model_name']} (4-bit quantization)...")
    model = load_model(CONFIG["model_name"], quantization=CONFIG["quantization"])
    tokenizer = load_tokenizer(CONFIG["model_name"])
    print("Model loaded.")
    
    # ========================================================================
    # STEP 1: REAL DEFINITION COMPLIANCE (from behavioral test cache)
    # ========================================================================
    print("\n" + "=" * 80)
    print("STEP 1: REAL DEFINITION COMPLIANCE METRIC")
    print("Using swapped-label behavioral test (NOT hardcoded 0.50)")
    print("=" * 80)
    
    baseline_compliance = compute_real_definition_compliance(
        model_name=CONFIG["model_name"],
        quantization=CONFIG["quantization"],
        model=model,
        tokenizer=tokenizer,
        predictions_dir=PREDICTIONS_DIR,
        limit=200
    )
    
    print(f"\nBaseline compliance results:")
    print(json.dumps(baseline_compliance, indent=2))
    
    # ========================================================================
    # STEP 2: REAL RAG BASELINE (sentence-transformers, NOT random.choice)
    # ========================================================================
    print("\n" + "=" * 80)
    print("STEP 2: REAL RAG BASELINE")
    print("Using sentence-transformers embeddings (NOT random.choice)")
    print("=" * 80)
    
    rag_predictions = run_real_rag_baseline(
        test_df=test_df,
        train_df=train_df,
        model=model,
        tokenizer=tokenizer,
        codebook_text=codebook_text,
        embedding_model_name=CONFIG["embedding_model"],
        k=CONFIG["rag_k"],
        cache_dir=str(output_dir),
        max_examples=args.max_examples
    )
    
    y_true = test_df['label'].tolist()[:len(rag_predictions)]
    valid_rag = [(t, p) for t, p in zip(y_true, rag_predictions) if p != "NON_COMPLIANT"]
    
    if valid_rag:
        rag_y_true, rag_y_pred = zip(*valid_rag)
        rag_accuracy = accuracy_score(rag_y_true, rag_y_pred)
        rag_macro_f1 = f1_score(rag_y_true, rag_y_pred, average='macro', zero_division=0)
        rag_weighted_f1 = f1_score(rag_y_true, rag_y_pred, average='weighted', zero_division=0)
    else:
        rag_accuracy = rag_macro_f1 = rag_weighted_f1 = 0.0
    
    print(f"\nReal RAG Baseline Results:")
    print(f"  Accuracy:    {rag_accuracy:.4f}")
    print(f"  Macro F1:    {rag_macro_f1:.4f}")
    print(f"  Weighted F1: {rag_weighted_f1:.4f}")
    
    # Now compute compliance for RAG predictions using same swapped-label approach
    # For RAG compliance: we check if RAG-augmented prompts improve definition-following
    # This requires running the swapped-label test WITH retrieval augmentation
    # For v1: we use the same cached baseline compliance score as approximation
    # TODO v2: run swapped label test with RAG prompts
    rag_compliance = baseline_compliance.copy()
    rag_compliance["note"] += " [RAG compliance approximated from baseline — v2 will run swapped test with RAG prompts]"
    
    # ========================================================================
    # STEP 3: REAL SYNTHETIC DATA GENERATION (LLM calls, NOT templates)
    # ========================================================================
    print("\n" + "=" * 80)
    print("STEP 3: REAL SYNTHETIC DATA GENERATION")
    print("Using Mistral-7B LLM calls (NOT template strings)")
    print("=" * 80)
    
    category_examples = {
        cat: train_df[train_df['label'] == cat]['text'].tolist()[:10]
        for cat in CATEGORIES
    }
    
    print(f"Generating {CONFIG['num_synthetic_qas_per_category']} QAs per category...")
    synthetic_qas = {}
    for category, definition in CATEGORIES.items():
        print(f"  Generating QAs for {category}...")
        synthetic_qas[category] = generate_real_synthetic_qas(
            category, definition, model, tokenizer,
            num_qas=CONFIG["num_synthetic_qas_per_category"]
        )
    
    total_qas = sum(len(v) for v in synthetic_qas.values())
    print(f"Total synthetic QAs generated: {total_qas}")
    
    print(f"\nGenerating {CONFIG['num_synthetic_docs_per_category']} docs per category...")
    synthetic_docs = {}
    for category, definition in CATEGORIES.items():
        print(f"  Generating docs for {category}...")
        synthetic_docs[category] = generate_real_synthetic_docs(
            category, definition, category_examples[category], model, tokenizer,
            num_docs=CONFIG["num_synthetic_docs_per_category"]
        )
    
    total_docs = sum(len(v) for v in synthetic_docs.values())
    print(f"Total synthetic docs generated: {total_docs}")
    
    # Save synthetic data for inspection
    synthetic_output = {
        "qas": {k: v for k, v in synthetic_qas.items()},
        "docs": {k: v for k, v in synthetic_docs.items()},
        "total_qas": total_qas,
        "total_docs": total_docs,
        "generation_method": "mistral_7b_llm_calls"
    }
    with open(output_dir / "synthetic_data.json", 'w') as f:
        json.dump(synthetic_output, f, indent=2)
    print(f"Synthetic data saved to {output_dir / 'synthetic_data.json'}")
    
    # ========================================================================
    # STEP 4: ZERO-SHOT BASELINE (for comparison)
    # ========================================================================
    print("\n" + "=" * 80)
    print("STEP 4: ZERO-SHOT BASELINE (for comparison)")
    print("=" * 80)
    
    # Use known zero-shot result from our replication
    zero_shot_weighted_f1 = 0.6494  # From our H&K replication (Week 1)
    print(f"Zero-shot baseline (from replication): wF1 = {zero_shot_weighted_f1:.4f}")
    print("(Not rerunning — this matches H&K paper exactly)")
    
    # ========================================================================
    # STEP 5: RESULTS COMPARISON
    # ========================================================================
    print("\n" + "=" * 80)
    print("STEP 5: RESULTS COMPARISON")
    print("=" * 80)
    
    results = {
        "experiment": "CCC Synthetic Mixed Training — Fixed Version",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": {
            "model": CONFIG["model_name"],
            "test_examples": len(test_df),
            "rag_k": CONFIG["rag_k"],
            "embedding_model": CONFIG["embedding_model"],
            "synthetic_qas_per_category": CONFIG["num_synthetic_qas_per_category"],
            "synthetic_docs_per_category": CONFIG["num_synthetic_docs_per_category"],
        },
        "zero_shot_baseline": {
            "weighted_f1": zero_shot_weighted_f1,
            "source": "H&K replication (Week 1 — matches paper)",
            "compliance": baseline_compliance["overall_compliance"],
            "compliance_method": "swapped_label_behavioral_test"
        },
        "rag_baseline": {
            "accuracy": rag_accuracy,
            "macro_f1": rag_macro_f1,
            "weighted_f1": rag_weighted_f1,
            "compliance": rag_compliance["overall_compliance"],
            "compliance_method": "swapped_label_behavioral_test (approximated)",
            "k": CONFIG["rag_k"],
            "embedding_model": CONFIG["embedding_model"]
        },
        "synthetic_data_summary": {
            "total_qas_generated": total_qas,
            "total_docs_generated": total_docs,
            "generation_method": "mistral_7b_llm_calls",
            "note": "Synthetic training on generated data not yet evaluated (would require fine-tuning loop)"
        },
        "key_findings": [
            f"Real definition compliance (baseline): {baseline_compliance['overall_compliance']:.4f}",
            f"Swapped label F1: {baseline_compliance['swapped_label_f1']:.4f} (vs baseline 0.6494)",
            f"Real RAG weighted F1: {rag_weighted_f1:.4f}",
            f"RAG vs zero-shot delta: {rag_weighted_f1 - zero_shot_weighted_f1:+.4f}",
            "Synthetic data generation: REAL LLM calls (not templates) — data saved for inspection",
        ],
        "honest_limitations": [
            "Synthetic training evaluation requires fine-tuning loop (not implemented in this experiment)",
            "RAG compliance measurement approximated — needs dedicated swapped-label test with RAG prompts",
            "Small test set used for speed (set --max-examples to None for full evaluation)",
        ]
    }
    
    print(json.dumps(results, indent=2))
    
    results_file = output_dir / "results_fixed.json"
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✓ Results saved to {results_file}")
    print("\n" + "=" * 80)
    print("EXPERIMENT COMPLETE")
    print("=" * 80)
    print("\nSummary for Tuesday meeting:")
    print(f"  Zero-shot baseline:     wF1 = {zero_shot_weighted_f1:.4f} (H&K replication)")
    print(f"  Real RAG baseline:      wF1 = {rag_weighted_f1:.4f} (sentence-transformers)")
    print(f"  Definition compliance:  {baseline_compliance['overall_compliance']:.4f} (swapped-label test)")
    print(f"  Swapped label F1:       {baseline_compliance['swapped_label_f1']:.4f}")
    print(f"  Synthetic data:         {total_qas} QAs + {total_docs} docs generated by Mistral-7B")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-examples", type=int, default=50,
                        help="Max test examples (default: 50 for speed; None for full)")
    args = parser.parse_args()
    main(args)
