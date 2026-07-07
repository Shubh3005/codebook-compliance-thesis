================================================================================
PATCH FOR generate_synthetic_data.py
================================================================================

Changes:
1. build_categories_dict() now also extracts Clarification + Negative Clarification
   (assumes load_codebook() entries have keys "Clarification" and one of
   "Negative Clarification" / "Exclusion" / "Exclusion Clarification" -- the script
   checks all three common key names defensively)
2. New CLI flag: --variant {with_clarification, no_clarification} (default: no_clarification,
   preserving current behavior as the baseline/control)
3. generate_real_synthetic_qas() and generate_real_synthetic_docs() take a `variant` arg
   and switch prompt templates accordingly
4. Output path includes the variant suffix so both runs don't overwrite each other:
   RESULTS_DIR / f"{dataset}_synthetic_experiment_{variant}" / "synthetic_data.json"

================================================================================
FULL UPDATED FILE
================================================================================

#!/usr/bin/env python3
"""
generate_synthetic_data.py
===========================
Generate synthetic QA pairs and focal-rewritten documents for a given
codebook dataset (bfrs, manifestos, or ccc), using Mistral-7B LLM calls.

Supports a clarification ablation via --variant:
    with_clarification : prompts include Clarification + Negative Clarification text
    no_clarification    : prompts use Definition only (original behavior)

Usage:
    python generate_synthetic_data.py --dataset ccc --variant with_clarification
    python generate_synthetic_data.py --dataset ccc --variant no_clarification

Author: Shubham Gupta
Advisor: Prof. Qunhua Li
"""

import json
import sys
import random
import argparse
from pathlib import Path

import pandas as pd
import numpy as np
import torch

CODE_DIR = Path(__file__).parent
sys.path.insert(0, str(CODE_DIR))

from codebook_utils import load_model, load_tokenizer, load_codebook, make_prompt, call_llm
from paths import RESULTS_DIR, TRAIN_DEV_TEST_DIR

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

CONFIG = {
    "model_name": "mistralai/Mistral-7B-Instruct-v0.2",
    "quantization": "4",
    "num_synthetic_qas_per_category": 10,
    "num_synthetic_docs_per_category": 5,
}

# Common key-name variants seen across codebook JSON files for the
# clarification / negative-clarification fields.
CLARIFICATION_KEYS = ["Clarification"]
NEG_CLARIFICATION_KEYS = ["Negative Clarification", "Exclusion Clarification", "Exclusion"]


def _first_present(entry, keys):
    for k in keys:
        v = entry.get(k)
        if v:
            return v
    return ""


def build_categories_dict(codebook_list, variant):
    """
    Build a {Label: {"definition":..., "clarification":..., "neg_clarification":...}} dict
    from the codebook_list returned by load_codebook().

    When variant == "no_clarification", clarification/neg_clarification are left as "".
    """
    categories = {}
    for entry in codebook_list:
        label = entry.get("Label")
        definition = entry.get("Definition", "")
        if not label:
            continue

        if variant == "with_clarification":
            clarification = _first_present(entry, CLARIFICATION_KEYS)
            neg_clarification = _first_present(entry, NEG_CLARIFICATION_KEYS)
        else:
            clarification = ""
            neg_clarification = ""

        categories[label] = {
            "definition": definition,
            "clarification": clarification,
            "neg_clarification": neg_clarification,
        }
    return categories


# ============================================================================
# GENERATION FUNCTIONS
# ============================================================================

def generate_real_synthetic_qas(category, cat_info, model, tokenizer, variant, num_qas=10):
    definition = cat_info["definition"]
    clarification = cat_info["clarification"]
    neg_clarification = cat_info["neg_clarification"]

    system_message = (
        "You are a research assistant creating training data for text classification. "
        "Generate diverse, definition-aware question-answer pairs that test understanding "
        "of the category definitions in this codebook."
    )

    if variant == "with_clarification" and (clarification or neg_clarification):
        # ---- VARIANT A: WITH clarification + negative clarification ----
        context_block = f"Category: {category}\nDefinition: {definition}"
        if clarification:
            context_block += f"\nClarification: {clarification}"
        if neg_clarification:
            context_block += f"\nWhat this category is NOT (negative clarification): {neg_clarification}"

        prompt_templates = [
            (f"Generate a question and answer pair that tests if someone understands this definition "
             f"AND its clarification:\n{context_block}\n\n"
             f"Format your response as:\nQ: [question]\nA: [answer]\n"
             f"The answer should incorporate both the definition and the clarification."),

            (f"Write a short passage (2-3 sentences) that clearly exemplifies '{category}', "
             f"satisfying both the definition and clarification below.\n{context_block}\n\n"
             f"Then explain which elements of the definition AND clarification are present.\n"
             f"Format: Story: [story]\nElements: [explanation]"),

            (f"{context_block}\n\n"
             f"Write a passage that is SIMILAR to {category} but, per the negative clarification "
             f"above, should NOT be classified as it. "
             f"Then explain which excluded condition applies.\n"
             f"Format: Story: [story]\nDistinction: [explanation]"),
        ]
    else:
        # ---- VARIANT B: definition only (original behavior) ----
        prompt_templates = [
            (f"Generate a question and answer pair that tests if someone understands this definition:\n"
             f"Category: {category}\nDefinition: {definition}\n\n"
             f"Format your response as:\nQ: [question]\nA: [answer]\n"
             f"The question should test understanding of the KEY elements in the definition."),

            (f"Write a short passage (2-3 sentences) that clearly exemplifies '{category}'.\n"
             f"Definition: {definition}\n\n"
             f"Then explain which elements of the definition are present.\n"
             f"Format: Story: [story]\nElements: [explanation]"),

            (f"Category '{category}' is defined as: {definition}\n\n"
             f"Write a passage that is SIMILAR to {category} but should NOT be classified as it. "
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
            "clarification": clarification,
            "neg_clarification": neg_clarification,
            "type": ["definition_understanding", "positive_example", "boundary_case"][i % 3],
            "generated_content": raw_output.strip(),
            "prompt_template_idx": i % len(prompt_templates),
            "variant": variant,
        })

    return qas


def generate_real_synthetic_docs(category, cat_info, examples, model, tokenizer, variant, num_docs=5):
    definition = cat_info["definition"]
    clarification = cat_info["clarification"]
    neg_clarification = cat_info["neg_clarification"]

    system_message = (
        "You are a research assistant creating training data for text classification. "
        "Rewrite text passages to clearly exemplify specific categories."
    )

    docs = []
    for i in range(num_docs):
        example = random.choice(examples) if examples else "A passage describing a relevant event."
        example_truncated = example[:300] if len(example) > 300 else example

        if variant == "with_clarification" and (clarification or neg_clarification):
            # ---- VARIANT A: WITH clarification + negative clarification ----
            context_block = f"Category: {category}\nDefinition: {definition}"
            if clarification:
                context_block += f"\nClarification: {clarification}"
            if neg_clarification:
                context_block += f"\nWhat this category is NOT (negative clarification): {neg_clarification}"

            template = (
                f"{context_block}\n\n"
                f"Rewrite the following text to be a clear example of '{category}', satisfying "
                f"the definition AND the clarification above, and clearly avoiding the conditions "
                f"described in the negative clarification. "
                f"Preserve the core content but emphasize the defining characteristics:\n\n"
                f"Original: {example_truncated}\n\n"
                f"Rewritten version:"
            )
        else:
            # ---- VARIANT B: definition only (original behavior) ----
            template = (
                f"Category: {category}\n"
                f"Definition: {definition}\n\n"
                f"Rewrite the following text to be a clear example of '{category}'. "
                f"Preserve the core content but emphasize the defining characteristics:\n\n"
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
            "clarification": clarification,
            "neg_clarification": neg_clarification,
            "original_example": example_truncated,
            "generated_doc": raw_output.strip(),
            "method": "focal_rewriting_llm",
            "variant": variant,
        })

    return docs


# ============================================================================
# MAIN
# ============================================================================

def main(args):
    dataset = args.dataset
    variant = args.variant
    print("=" * 80)
    print(f"SYNTHETIC DATA GENERATION — {dataset.upper()} — variant={variant}")
    print("=" * 80)

    output_dir = RESULTS_DIR / f"{dataset}_synthetic_experiment_{variant}"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nLoading {dataset} train data...")
    train_df = pd.read_csv(TRAIN_DEV_TEST_DIR / f"{dataset}_train.csv")
    train_df = train_df.dropna(subset=["label"])
    if args.max_examples:
        train_df = train_df.head(args.max_examples * 5)
    print(f"Train (labeled): {len(train_df)} examples")

    codebook_list, instruction_dict, _ = load_codebook(dataset)
    categories = build_categories_dict(codebook_list, variant)

    train_labels = set(train_df["label"].unique())
    categories = {k: v for k, v in categories.items() if k in train_labels}

    print(f"\nUsing {len(categories)} categories present in train data (variant={variant}):")
    for cat, info in categories.items():
        has_clar = "yes" if (info["clarification"] or info["neg_clarification"]) else "no"
        print(f"  - {cat}  (clarification used: {has_clar})")

    category_examples = {
        cat: train_df[train_df['label'] == cat]['text'].tolist()[:10]
        for cat in categories
    }
    empty_cats = [c for c, ex in category_examples.items() if not ex]
    if empty_cats:
        print(f"\nWarning: {len(empty_cats)} categories have no train examples, skipping docs for: {empty_cats}")

    print(f"\nLoading {CONFIG['model_name']} (4-bit quantization)...")
    model = load_model(CONFIG["model_name"], quantization=CONFIG["quantization"])
    tokenizer = load_tokenizer(CONFIG["model_name"])
    print("Model loaded.")

    print(f"\nGenerating {CONFIG['num_synthetic_qas_per_category']} QAs per category...")
    synthetic_qas = {}
    for category, cat_info in categories.items():
        print(f"  Generating QAs for {category}...")
        synthetic_qas[category] = generate_real_synthetic_qas(
            category, cat_info, model, tokenizer, variant,
            num_qas=CONFIG["num_synthetic_qas_per_category"]
        )
    total_qas = sum(len(v) for v in synthetic_qas.values())
    print(f"Total synthetic QAs generated: {total_qas}")

    print(f"\nGenerating {CONFIG['num_synthetic_docs_per_category']} docs per category...")
    synthetic_docs = {}
    for category, cat_info in categories.items():
        if not category_examples[category]:
            continue
        print(f"  Generating docs for {category}...")
        synthetic_docs[category] = generate_real_synthetic_docs(
            category, cat_info, category_examples[category], model, tokenizer, variant,
            num_docs=CONFIG["num_synthetic_docs_per_category"]
        )
    total_docs = sum(len(v) for v in synthetic_docs.values())
    print(f"Total synthetic docs generated: {total_docs}")

    synthetic_output = {
        "dataset": dataset,
        "variant": variant,
        "qas": synthetic_qas,
        "docs": synthetic_docs,
        "total_qas": total_qas,
        "total_docs": total_docs,
        "generation_method": "mistral_7b_llm_calls"
    }
    out_path = output_dir / "synthetic_data.json"
    with open(out_path, 'w') as f:
        json.dump(synthetic_output, f, indent=2)
    print(f"\nSynthetic data saved to {out_path}")

    print("\n" + "=" * 80)
    print("SYNTHETIC DATA GENERATION COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, choices=["bfrs", "manifestos", "ccc"],
                        help="Dataset to generate synthetic data for")
    parser.add_argument("--variant", type=str, default="no_clarification",
                        choices=["with_clarification", "no_clarification"],
                        help="Whether to include Clarification + Negative Clarification "
                             "text in generation prompts (default: no_clarification, "
                             "matches prior behavior)")
    parser.add_argument("--max-examples", type=int, default=None,
                        help="Limit train examples per category (for testing)")
    args = parser.parse_args()
    main(args)
