#!/usr/bin/env python3
"""
generate_synthetic_groq.py
==========================
Generate synthetic training data for CCC using Groq LLaMA-3.3-70B via API.
Replaces the Mistral-7B self-generation approach — stronger model, no circular dependency.

Targets: 40 QAs + 20 docs per category × 8 CCC categories = 480 examples total.

Usage:
    python generate_synthetic_groq.py --dataset ccc --variant no_clarification
    GROQ_API_KEY=xxx python generate_synthetic_groq.py --dataset ccc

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
from collections import Counter

import pandas as pd

CODE_DIR = Path(__file__).parent
sys.path.insert(0, str(CODE_DIR))

from codebook_utils import load_codebook
from paths import RESULTS_DIR, TRAIN_DEV_TEST_DIR

random.seed(42)

# ── Groq config ───────────────────────────────────────────────────────────────
GROQ_MODEL = "llama-3.3-70b-versatile"
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
NUM_QAS_PER_CATEGORY = 40
NUM_DOCS_PER_CATEGORY = 20

CCC_LABELS = [
    "PROTEST", "RALLY", "DEMONSTRATION", "MARCH",
    "CARAVAN", "BICYCLE_RIDE", "DIRECT_ACTION", "COUNTER_PROTEST"
]

# ── Groq API call ─────────────────────────────────────────────────────────────
def groq_call(prompt: str, api_key: str, temperature: float = 0.85,
               max_tokens: int = 300, retries: int = 3) -> str:
    import requests as _requests
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    body = json.dumps({
        "model": GROQ_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }).encode()

    import requests as req_lib
    for attempt in range(retries):
        try:
            resp = req_lib.post(GROQ_API_URL, headers=headers, data=body, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()
        except Exception as e:
            if attempt < retries - 1:
                wait = 2 ** attempt
                print(f"    Retry {attempt+1}/{retries} after {wait}s: {e}")
                time.sleep(wait)
            else:
                print(f"    Failed after {retries} attempts: {e}")
                return ""
    return ""


# ── QA generation ─────────────────────────────────────────────────────────────
QA_TEMPLATES = [
    # Template 1: News article style
    lambda cat, defn, ex: f"""You are creating training data for a text classification model.

Category: {cat}
Definition: {defn}

Write a realistic NEWS ARTICLE excerpt (3-4 sentences) that clearly exemplifies '{cat}'.
The text should contain specific details: location, date, number of participants, and what occurred.
Do NOT mention the category name in the text.
Output ONLY the text, nothing else.""",

    # Template 2: Social media / eyewitness
    lambda cat, defn, ex: f"""You are creating training data for a text classification model.

Category: {cat}
Definition: {defn}

Write a realistic SOCIAL MEDIA POST or eyewitness account (2-3 sentences) describing an event that fits '{cat}'.
Include specific details that make the category clear without naming it.
Output ONLY the text, nothing else.""",

    # Template 3: Academic/report style
    lambda cat, defn, ex: f"""You are creating training data for a text classification model.

Category: {cat}
Definition: {defn}

Write a SHORT RESEARCH REPORT excerpt (3-4 sentences) documenting an event that exemplifies '{cat}'.
Use formal language with quantitative details where possible.
Do NOT use the word '{cat}' in the text.
Output ONLY the text, nothing else.""",

    # Template 4: Hard negative (near-miss)
    lambda cat, defn, ex: f"""You are creating training data for a text classification model.

Category: {cat}
Definition: {defn}

Write a realistic text (3-4 sentences) about an event that is CLEARLY a '{cat}' and not anything else.
The text should include at least one detail that distinguishes it from similar categories.
Output ONLY the text, nothing else.""",

    # Template 5: Based on real example, rewritten
    lambda cat, defn, ex: f"""You are creating training data for a text classification model.

Category: {cat}
Definition: {defn}

Rewrite the following real example to be a clearer, more archetypal example of '{cat}'.
Change names, locations, and details but preserve the core structure.
Original: {ex[:300] if ex else 'Activists gathered in the city center to demonstrate.'}

Output ONLY the rewritten text, nothing else.""",
]


def generate_qas(category: str, definition: str, examples: list,
                 api_key: str, variant: str, num_qas: int) -> list:
    results = []
    templates = QA_TEMPLATES * (num_qas // len(QA_TEMPLATES) + 1)
    random.shuffle(templates)

    for i, template_fn in enumerate(templates[:num_qas]):
        ex = random.choice(examples) if examples else ""
        prompt = template_fn(category, definition, ex)
        text = groq_call(prompt, api_key, temperature=0.85 + random.uniform(-0.1, 0.1))
        if text and len(text) > 30:
            results.append({
                "category": category,
                "generated_content": text,
                "template_idx": i % len(QA_TEMPLATES),
                "variant": variant,
                "method": "groq_llama33_70b",
            })
        if (i + 1) % 10 == 0:
            print(f"      {i+1}/{num_qas} QAs done for {category}")
        time.sleep(0.3)  # rate limit buffer

    return results


def generate_docs(category: str, definition: str, examples: list,
                  api_key: str, variant: str, num_docs: int) -> list:
    results = []
    for i in range(num_docs):
        ex = random.choice(examples) if examples else "Activists gathered to demonstrate."
        prompt = f"""You are creating training data for a text classification model.

Category: {category}
Definition: {definition}

Rewrite the following text to be a clearer, more prototypical example of '{category}'.
Preserve the core event but make the defining characteristics more explicit.
Do NOT use the word '{category}' in your rewrite.

Original: {ex[:400]}

Output ONLY the rewritten text, nothing else."""

        text = groq_call(prompt, api_key, temperature=0.75)
        if text and len(text) > 30:
            results.append({
                "category": category,
                "original_example": ex[:400],
                "generated_doc": text,
                "variant": variant,
                "method": "groq_llama33_70b_focal_rewrite",
            })
        time.sleep(0.3)

    return results


# ── Main ──────────────────────────────────────────────────────────────────────
def main(args):
    api_key = args.api_key or os.environ.get("GROQ_API_KEY", "")
    if not api_key:
        print("ERROR: GROQ_API_KEY not set. Pass --api-key or set env var.")
        sys.exit(1)

    dataset = args.dataset
    variant = args.variant
    print("=" * 80)
    print(f"GROQ SYNTHETIC DATA GENERATION — {dataset.upper()} — variant={variant}")
    print(f"Model: {GROQ_MODEL}")
    print(f"Target: {NUM_QAS_PER_CATEGORY} QAs + {NUM_DOCS_PER_CATEGORY} docs × {len(CCC_LABELS)} categories")
    print("=" * 80)

    output_dir = RESULTS_DIR / f"{dataset}_synthetic_experiment_{variant}_groq"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load train data for real examples
    train_df = pd.read_csv(TRAIN_DEV_TEST_DIR / f"{dataset}_train.csv")
    train_df = train_df.dropna(subset=["label"])
    print(f"Train set: {len(train_df)} examples")

    # Load codebook
    codebook_list, _, _ = load_codebook(dataset)

    # Build categories — use ALL CCC labels, not just those in train set
    categories = {}
    for entry in codebook_list:
        label = entry.get("Label")
        if label and label in CCC_LABELS:
            categories[label] = entry.get("Definition", "")
    
    # Fill in any missing labels with basic definition
    for label in CCC_LABELS:
        if label not in categories:
            categories[label] = f"An event classified as {label}."
            print(f"  Warning: {label} not in codebook, using placeholder definition")

    print(f"\nGenerating for {len(categories)} categories:")
    for cat, defn in categories.items():
        print(f"  - {cat}: {defn[:80]}...")

    # Real examples per category (for focal rewriting)
    category_examples = {
        cat: train_df[train_df['label'] == cat]['text'].tolist()[:20]
        for cat in categories
    }

    # Generate QAs
    print(f"\n{'='*60}")
    print(f"GENERATING QAs ({NUM_QAS_PER_CATEGORY} per category)...")
    synthetic_qas = {}
    for cat, defn in categories.items():
        print(f"\n  [{list(categories.keys()).index(cat)+1}/{len(categories)}] {cat}...")
        synthetic_qas[cat] = generate_qas(
            cat, defn, category_examples[cat],
            api_key, variant, NUM_QAS_PER_CATEGORY
        )
        print(f"    Generated {len(synthetic_qas[cat])} QAs")

    total_qas = sum(len(v) for v in synthetic_qas.values())
    print(f"\nTotal QAs: {total_qas}")

    # Generate docs
    print(f"\n{'='*60}")
    print(f"GENERATING DOCS ({NUM_DOCS_PER_CATEGORY} per category)...")
    synthetic_docs = {}
    for cat, defn in categories.items():
        if not category_examples[cat]:
            print(f"  Skipping {cat} — no real examples for focal rewriting")
            synthetic_docs[cat] = []
            continue
        print(f"\n  [{list(categories.keys()).index(cat)+1}/{len(categories)}] {cat}...")
        synthetic_docs[cat] = generate_docs(
            cat, defn, category_examples[cat],
            api_key, variant, NUM_DOCS_PER_CATEGORY
        )
        print(f"    Generated {len(synthetic_docs[cat])} docs")

    total_docs = sum(len(v) for v in synthetic_docs.values())
    print(f"\nTotal docs: {total_docs}")

    # Label distribution check
    all_labels = (
        [x["category"] for qas in synthetic_qas.values() for x in qas] +
        [x["category"] for docs in synthetic_docs.values() for x in docs]
    )
    print(f"\nLabel distribution: {dict(Counter(all_labels))}")

    # Save
    output = {
        "dataset": dataset,
        "variant": variant,
        "generation_model": GROQ_MODEL,
        "generation_method": "groq_api_llama33_70b",
        "qas": synthetic_qas,
        "docs": synthetic_docs,
        "total_qas": total_qas,
        "total_docs": total_docs,
        "total_examples": total_qas + total_docs,
    }
    out_path = output_dir / "synthetic_data.json"
    with open(out_path, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved to {out_path}")
    print(f"Total training examples: {total_qas + total_docs}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="ccc", choices=["bfrs", "manifestos", "ccc"])
    parser.add_argument("--variant", default="no_clarification",
                        choices=["with_clarification", "no_clarification"])
    parser.add_argument("--api-key", default=None, help="Groq API key (or set GROQ_API_KEY env var)")
    args = parser.parse_args()
    main(args)
