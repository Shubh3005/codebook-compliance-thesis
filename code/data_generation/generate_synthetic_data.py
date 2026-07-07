#!/usr/bin/env python3
"""
generate_synthetic_data.py
===========================
Generate synthetic QA pairs and focal-rewritten documents for a given
codebook dataset (bfrs, manifestos, or ccc), using Mistral-7B LLM calls.

Dataset-parameterized extraction of the generation logic originally in
ccc_experiment_fixed.py (Step 3).

Usage:
    python generate_synthetic_data.py --dataset bfrs
    python generate_synthetic_data.py --dataset manifestos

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


def build_categories_dict(codebook_list, variant="no_clarification"):
    categories = {}
    for entry in codebook_list:
        label = entry.get("Label")
        definition = entry.get("Definition", "")
        if not label:
            continue
        clarification = entry.get("Clarification", "") if variant == "with_clarification" else ""
        categories[label] = {"definition": definition, "clarification": clarification}
    return categories


def generate_real_synthetic_qas(category, cat_info, model, tokenizer, variant="no_clarification", num_qas=10):
    definition = cat_info["definition"]
    clarification = cat_info["clarification"]

    system_message = (
        "You are a research assistant creating training data for text classification. "
        "Generate diverse, definition-aware question-answer pairs that test understanding "
        "of the category definitions in this codebook."
    )

    if variant == "with_clarification" and clarification:
        context = f"Category: {category}\nDefinition: {definition}\nClarification: {clarification}"
        prompt_templates = [
            (f"Generate a question and answer pair that tests understanding of this definition "
             f"AND clarification:\n{context}\n\n"
             f"Format:\nQ: [question]\nA: [answer]\n"
             f"The answer should incorporate both the definition and the clarification."),
            (f"Write a short passage (2-3 sentences) that clearly exemplifies '{category}', "
             f"satisfying the definition AND clarification:\n{context}\n\n"
             f"Then explain which elements are present.\n"
             f"Format: Story: [story]\nElements: [explanation]"),
            (f"{context}\n\n"
             f"Write a passage SIMILAR to {category} but that violates the clarification and "
             f"should NOT be classified as it. Explain which part of the clarification fails.\n"
             f"Format: Story: [story]\nDistinction: [explanation]"),
        ]
    else:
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

        raw_output = call_llm(prompt, model, tokenizer, max_new_tokens=150,
                               do_sample=True, temperature=0.85, top_p=0.95, seed=42 + i)

        qas.append({
            "category": category,
            "definition": definition,
            "clarification": clarification,
            "type": ["definition_understanding", "positive_example", "boundary_case"][i % 3],
            "generated_content": raw_output.strip(),
            "prompt_template_idx": i % len(prompt_templates),
            "variant": variant,
        })

    return qas


def generate_real_synthetic_docs(category, cat_info, examples, model, tokenizer, variant="no_clarification", num_docs=5):
    definition = cat_info["definition"]
    clarification = cat_info["clarification"]

    system_message = (
        "You are a research assistant creating training data for text classification. "
        "Rewrite text passages to clearly exemplify specific categories."
    )

    docs = []
    for i in range(num_docs):
        example = random.choice(examples) if examples else "A passage describing a relevant event."
        example_truncated = example[:300] if len(example) > 300 else example

        if variant == "with_clarification" and clarification:
            template = (
                f"Category: {category}\n"
                f"Definition: {definition}\n"
                f"Clarification: {clarification}\n\n"
                f"Rewrite the following text to be a clear example of '{category}', "
                f"satisfying both the definition AND the clarification above. "
                f"Preserve the core content but emphasize the defining characteristics:\n\n"
                f"Original: {example_truncated}\n\n"
                f"Rewritten version:"
            )
        else:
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

        raw_output = call_llm(prompt, model, tokenizer, max_new_tokens=200,
                               do_sample=True, temperature=0.85, top_p=0.95, seed=142 + i)

        docs.append({
            "category": category,
            "definition": definition,
            "clarification": clarification,
            "original_example": example_truncated,
            "generated_doc": raw_output.strip(),
            "method": "focal_rewriting_llm",
            "variant": variant,
        })

    return docs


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

    print(f"\nUsing {len(categories)} categories (variant={variant}):")
    for cat, info in categories.items():
        has_clar = "yes" if info["clarification"] else "no"
        print(f"  - {cat}  (clarification: {has_clar})")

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
    for category in categories:
        print(f"  Generating QAs for {category}...")
        synthetic_qas[category] = generate_real_synthetic_qas(
            category, categories[category], model, tokenizer, variant,
            num_qas=CONFIG["num_synthetic_qas_per_category"]
        )
    total_qas = sum(len(v) for v in synthetic_qas.values())
    print(f"Total synthetic QAs generated: {total_qas}")

    print(f"\nGenerating {CONFIG['num_synthetic_docs_per_category']} docs per category...")
    synthetic_docs = {}
    for category in categories:
        if not category_examples[category]:
            continue
        print(f"  Generating docs for {category}...")
        synthetic_docs[category] = generate_real_synthetic_docs(
            category, categories[category], category_examples[category], model, tokenizer, variant,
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
    parser.add_argument("--dataset", type=str, required=True, choices=["bfrs", "manifestos", "ccc"])
    parser.add_argument("--variant", type=str, default="no_clarification",
                        choices=["with_clarification", "no_clarification"],
                        help="Include Clarification in prompts (default: no_clarification)")
    parser.add_argument("--max-examples", type=int, default=None,
                        help="Limit train examples per category (for testing)")
    args = parser.parse_args()
    main(args)
