#!/usr/bin/env python3
"""
generate_synthetic_improved.py
================================
Improved synthetic data generation for CCC using Mistral-7B on ICDS.
Key improvements over original:
1. More diverse prompt templates (6 types vs 3)
2. Explicit boundary/contrast prompts forcing category distinction
3. More examples per category (30 QAs + 15 docs vs 10 + 5)
4. Hard negative examples that look like one category but are another
5. Definition-grounded generation — forces model to cite definition elements

Author: Shubham Gupta
Advisor: Prof. Qunhua Li
"""

import json, os, sys, random, argparse, datetime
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

MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.2"
NUM_QAS_PER_CATEGORY = 30
NUM_DOCS_PER_CATEGORY = 15

CCC_LABELS = [
    "PROTEST", "RALLY", "DEMONSTRATION", "MARCH",
    "CARAVAN", "BICYCLE_RIDE", "DIRECT_ACTION", "COUNTER_PROTEST"
]

# Key distinguishing features per category — forces boundary-aware generation
CATEGORY_DISTINCTIONS = {
    "PROTEST": "crowd expressing disapproval AT a SPECIFIC TARGET (government, company, person). Must have a target.",
    "RALLY": "crowd reinforcing MUTUAL SUPPORT among themselves. Speeches directed AT EACH OTHER, not at a target.",
    "DEMONSTRATION": "crowd showing support TO AN EXTERNAL AUDIENCE using signs/banners/flags. No specific target.",
    "MARCH": "crowd MOVING ON FOOT from one location to another. Movement is the defining feature.",
    "CARAVAN": "crowd moving in MOTORIZED VEHICLES (cars, trucks, motorcycles). Vehicles are required.",
    "BICYCLE_RIDE": "crowd moving MOSTLY OR ENTIRELY WITH BICYCLES. Bicycles are required.",
    "DIRECT_ACTION": "CIVIL DISOBEDIENCE or physical disruption of normal activity. Must disrupt something.",
    "COUNTER_PROTEST": "organized DIRECTLY IN RESPONSE TO another protest event. The other event must exist.",
}

# Confusable pairs — used to generate hard boundary examples
CONFUSABLE_PAIRS = [
    ("PROTEST", "DEMONSTRATION"),   # both stationary, both express something
    ("RALLY", "PROTEST"),           # both gatherings, but target vs mutual support
    ("MARCH", "DEMONSTRATION"),     # march moves, demonstration is stationary
    ("CARAVAN", "MARCH"),           # same structure but vehicles vs feet
    ("DIRECT_ACTION", "PROTEST"),   # direct action disrupts, protest doesn't need to
    ("COUNTER_PROTEST", "PROTEST"), # counter-protest is response to another event
]


def make_qa_prompts(category, definition, distinction, examples, tokenizer):
    """6 diverse prompt templates per category."""
    ex = random.choice(examples) if examples else "Activists gathered to make their voices heard."
    ex_short = ex[:300]

    prompts = [
        # Template 1: News article with required elements
        (f"Write a realistic 3-sentence NEWS ARTICLE excerpt about a {category}.\n"
         f"Definition: {definition}\n"
         f"Key feature that MUST appear: {distinction}\n"
         f"Do NOT use the word '{category}' in the text.\n"
         f"Output ONLY the news text."),

        # Template 2: Definition understanding Q&A
        (f"Generate a Q&A pair testing understanding of this definition:\n"
         f"Category: {category}\nDefinition: {definition}\n"
         f"The answer must explicitly reference: {distinction}\n"
         f"Format:\nQ: [question about what makes something a {category}]\n"
         f"A: [answer citing the definition]"),

        # Template 3: Positive example with explanation
        (f"Category: {category}\nDefinition: {definition}\n"
         f"Write a 2-sentence story that is clearly a {category}, then list which elements from the definition are present.\n"
         f"Format:\nStory: [story]\nElements present: [list the definitional elements]"),

        # Template 4: Boundary case — what it IS NOT
        (f"Category: {category}\nDefinition: {definition}\n"
         f"Critical distinction: {distinction}\n"
         f"Write a 2-sentence text that IS a {category}.\n"
         f"Then explain in one sentence what would need to change to make it NOT a {category}.\n"
         f"Format:\nText: [text]\nWhat would change it: [explanation]"),

        # Template 5: Rewrite based on real example
        (f"Category: {category}\nDefinition: {definition}\n"
         f"Rewrite this real example to more clearly exemplify '{category}'.\n"
         f"Make sure: {distinction}\n"
         f"Original: {ex_short}\n"
         f"Output ONLY the rewritten text."),

        # Template 6: Social media / eyewitness style
        (f"Write a realistic SOCIAL MEDIA POST (2-3 sentences) describing a {category}.\n"
         f"Definition: {definition}\n"
         f"The post must make clear: {distinction}\n"
         f"Do NOT name the category. Output ONLY the post."),
    ]

    formatted = []
    for template in prompts:
        system = "You are a research assistant creating training data for political event classification."
        try:
            prompt = make_prompt(tokenizer, system, template)
        except Exception:
            prompt = f"[INST] {system}\n\n{template} [/INST]"
        formatted.append(prompt)
    return formatted


def make_boundary_prompt(category_a, category_b, def_a, def_b, dist_a, dist_b, tokenizer):
    """Generate a hard boundary example distinguishing two confusable categories."""
    template = (
        f"These two categories are often confused:\n\n"
        f"Category A: {category_a}\nDefinition: {def_a}\nKey feature: {dist_a}\n\n"
        f"Category B: {category_b}\nDefinition: {def_b}\nKey feature: {dist_b}\n\n"
        f"Write TWO short texts (2 sentences each):\n"
        f"Text 1: clearly a {category_a} (not {category_b})\n"
        f"Text 2: clearly a {category_b} (not {category_a})\n\n"
        f"Format:\n{category_a}: [text]\n{category_b}: [text]"
    )
    system = "You are a research assistant creating training data for political event classification."
    try:
        return make_prompt(tokenizer, system, template)
    except Exception:
        return f"[INST] {system}\n\n{template} [/INST]"


def generate_qas(category, definition, distinction, examples, model, tokenizer, num_qas):
    prompts = make_qa_prompts(category, definition, distinction, examples, tokenizer)
    results = []
    # Cycle through prompts to hit num_qas
    for i in range(num_qas):
        prompt = prompts[i % len(prompts)]
        output = call_llm(prompt, model, tokenizer, max_new_tokens=250,
                         do_sample=True, temperature=0.8, top_p=0.9, seed=42+i)
        if output and len(output.strip()) > 20:
            results.append({
                "category": category,
                "generated_content": output.strip(),
                "template_idx": i % len(prompts),
                "method": "improved_mistral_7b",
                "variant": "no_clarification",
            })
    return results


def generate_docs(category, definition, distinction, examples, model, tokenizer, num_docs):
    results = []
    for i in range(num_docs):
        ex = random.choice(examples) if examples else "Activists gathered."
        template = (
            f"Category: {category}\n"
            f"Definition: {definition}\n"
            f"Critical element that MUST be present: {distinction}\n\n"
            f"Rewrite the following text to be a clearer, more prototypical {category}.\n"
            f"Make sure the critical element is explicit in the rewrite.\n"
            f"Do NOT use the word '{category}'.\n\n"
            f"Original: {ex[:350]}\n\n"
            f"Rewritten:"
        )
        system = "You are a research assistant creating training data for political event classification."
        try:
            prompt = make_prompt(tokenizer, system, template)
        except Exception:
            prompt = f"[INST] {system}\n\n{template} [/INST]"

        output = call_llm(prompt, model, tokenizer, max_new_tokens=200,
                         do_sample=True, temperature=0.85, top_p=0.95, seed=142+i)
        if output and len(output.strip()) > 20:
            results.append({
                "category": category,
                "original_example": ex[:350],
                "generated_doc": output.strip(),
                "method": "improved_focal_rewrite",
                "variant": "no_clarification",
            })
    return results


def generate_boundary_examples(categories, model, tokenizer):
    """Generate hard boundary examples for confusable pairs."""
    results = []
    for cat_a, cat_b in CONFUSABLE_PAIRS:
        if cat_a not in categories or cat_b not in categories:
            continue
        def_a = categories[cat_a]["definition"]
        def_b = categories[cat_b]["definition"]
        dist_a = CATEGORY_DISTINCTIONS[cat_a]
        dist_b = CATEGORY_DISTINCTIONS[cat_b]

        prompt = make_boundary_prompt(cat_a, cat_b, def_a, def_b, dist_a, dist_b, tokenizer)
        output = call_llm(prompt, model, tokenizer, max_new_tokens=300,
                         do_sample=True, temperature=0.7, top_p=0.9, seed=999)
        if output and len(output.strip()) > 20:
            # Try to split into two examples
            lines = output.strip().split('\n')
            for line in lines:
                for label in CCC_LABELS:
                    if line.startswith(f"{label}:"):
                        text = line[len(label)+1:].strip()
                        if len(text) > 20:
                            results.append({
                                "category": label,
                                "generated_content": text,
                                "template_idx": "boundary",
                                "confusable_with": cat_b if label == cat_a else cat_a,
                                "method": "boundary_contrast",
                                "variant": "no_clarification",
                            })
    return results


def main(args):
    dataset = args.dataset
    variant = "no_clarification"

    print("=" * 80)
    print(f"IMPROVED SYNTHETIC DATA GENERATION — {dataset.upper()}")
    print(f"Target: {NUM_QAS_PER_CATEGORY} QAs + {NUM_DOCS_PER_CATEGORY} docs × 8 categories")
    print(f"+ boundary contrast examples for {len(CONFUSABLE_PAIRS)} confusable pairs")
    print("=" * 80)

    output_dir = RESULTS_DIR / f"{dataset}_synthetic_experiment_{variant}_improved"
    output_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(TRAIN_DEV_TEST_DIR / f"{dataset}_train.csv")
    train_df = train_df.dropna(subset=["label"])
    print(f"Train set: {len(train_df)} examples")

    codebook_list, _, _ = load_codebook(dataset)
    categories = {}
    for entry in codebook_list:
        label = entry.get("Label")
        if label and label in CCC_LABELS:
            categories[label] = {
                "definition": entry.get("Definition", ""),
                "clarification": "",
            }

    # Fill missing categories with placeholder
    for label in CCC_LABELS:
        if label not in categories:
            categories[label] = {"definition": f"An event classified as {label}.", "clarification": ""}

    category_examples = {
        cat: train_df[train_df['label'] == cat]['text'].tolist()[:20]
        for cat in CCC_LABELS
    }

    print(f"\nLoading {MODEL_NAME} (4-bit)...")
    model = load_model(MODEL_NAME, quantization="4")
    tokenizer = load_tokenizer(MODEL_NAME)
    print("Model loaded.")

    # Generate QAs
    print(f"\n{'='*60}")
    print(f"GENERATING QAs ({NUM_QAS_PER_CATEGORY} per category)...")
    synthetic_qas = {}
    for cat in CCC_LABELS:
        print(f"\n  {cat}...")
        synthetic_qas[cat] = generate_qas(
            cat, categories[cat]["definition"],
            CATEGORY_DISTINCTIONS[cat],
            category_examples[cat], model, tokenizer, NUM_QAS_PER_CATEGORY
        )
        print(f"    → {len(synthetic_qas[cat])} QAs")

    total_qas = sum(len(v) for v in synthetic_qas.values())

    # Generate docs
    print(f"\n{'='*60}")
    print(f"GENERATING DOCS ({NUM_DOCS_PER_CATEGORY} per category)...")
    synthetic_docs = {}
    for cat in CCC_LABELS:
        if not category_examples[cat]:
            print(f"  {cat} — SKIP (no real examples)")
            synthetic_docs[cat] = []
            continue
        print(f"\n  {cat}...")
        synthetic_docs[cat] = generate_docs(
            cat, categories[cat]["definition"],
            CATEGORY_DISTINCTIONS[cat],
            category_examples[cat], model, tokenizer, NUM_DOCS_PER_CATEGORY
        )
        print(f"    → {len(synthetic_docs[cat])} docs")

    total_docs = sum(len(v) for v in synthetic_docs.values())

    # Generate boundary examples
    print(f"\n{'='*60}")
    print(f"GENERATING BOUNDARY CONTRAST EXAMPLES...")
    boundary_examples = generate_boundary_examples(categories, model, tokenizer)
    print(f"  → {len(boundary_examples)} boundary examples")

    print(f"\nTotal QAs:        {total_qas}")
    print(f"Total docs:       {total_docs}")
    print(f"Total boundary:   {len(boundary_examples)}")
    print(f"Total:            {total_qas + total_docs + len(boundary_examples)}")

    output = {
        "dataset": dataset,
        "variant": variant,
        "generation_model": MODEL_NAME,
        "generation_method": "improved_mistral_7b_with_boundary",
        "qas": synthetic_qas,
        "docs": synthetic_docs,
        "boundary_examples": boundary_examples,
        "total_qas": total_qas,
        "total_docs": total_docs,
        "total_boundary": len(boundary_examples),
        "total_examples": total_qas + total_docs + len(boundary_examples),
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    out_path = output_dir / "synthetic_data.json"
    with open(out_path, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="ccc", choices=["bfrs", "manifestos", "ccc"])
    args = parser.parse_args()
    main(args)
