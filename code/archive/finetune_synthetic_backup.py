================================================================================
PATCH FOR finetune_synthetic.py
================================================================================

Changes (minimal — only 4 lines functionally change):
1. New CLI flag: --variant {with_clarification, no_clarification} (default: no_clarification)
2. output_dir includes variant suffix:
   RESULTS_DIR / f"{dataset}_synthetic_experiment_{variant}" / "finetuning"
3. synthetic_data_path points to the matching variant's synthetic_data.json:
   RESULTS_DIR / f"{dataset}_synthetic_experiment_{variant}" / "synthetic_data.json"
4. results["config"]["variant"] = variant (for traceability in finetuning_results.json)

Everything else (LoRA config, training loop, evaluation logic) is UNCHANGED.

================================================================================
FULL UPDATED FILE
================================================================================

#!/usr/bin/env python3
"""
finetune_synthetic.py
=====================
Fine-tune Mistral-7B on synthetic data (BFRS, Manifestos, or CCC) using LoRA.
Dataset-parameterized version. Supports the clarification ablation via --variant,
matching generate_synthetic_data.py's --variant flag.

Usage:
    python finetune_synthetic.py --dataset ccc --variant with_clarification
    python finetune_synthetic.py --dataset ccc --variant no_clarification --max-examples 50

Author: Shubham Gupta
Advisor: Prof. Qunhua Li
"""

import json
import os
import sys
import random
import argparse
import datetime
from pathlib import Path

import pandas as pd
import numpy as np
import torch
from datasets import Dataset
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM, SFTConfig
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from sklearn.metrics import f1_score, accuracy_score

CODE_DIR = Path(__file__).parent
sys.path.insert(0, str(CODE_DIR))

from codebook_utils import load_model, load_tokenizer, load_codebook, make_prompt, call_llm
from paths import RESULTS_DIR, TRAIN_DEV_TEST_DIR, PREDICTIONS_DIR

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.2"
QUANTIZATION = "4"
LORA_R = 8
LORA_ALPHA = 8
LORA_DROPOUT = 0.05
TARGET_MODULES = ["q_proj", "v_proj"]
LEARNING_RATE = 3e-5
NUM_EPOCHS = 2
BATCH_SIZE = 1
GRADIENT_ACCUMULATION = 16


def build_categories_dict(codebook_list):
    """Build {Label: Definition} dict from load_codebook() output."""
    categories = {}
    for entry in codebook_list:
        label = entry.get("Label")
        definition = entry.get("Definition", "")
        if label:
            categories[label] = definition
    return categories


def load_synthetic_data(synthetic_data_path):
    with open(synthetic_data_path) as f:
        d = json.load(f)
    print(f"Loaded synthetic data (variant={d.get('variant', 'unknown')}):")
    print(f"  QAs: {d['total_qas']} across {len(d['qas'])} categories")
    print(f"  Docs: {d['total_docs']} across {len(d['docs'])} categories")
    return d


def format_synthetic_for_training(synthetic_data, tokenizer, categories):
    categories_str = "\n".join([f"{cat}: {defn}" for cat, defn in categories.items()])
    training_examples = []

    for category, qas in synthetic_data['qas'].items():
        for qa in qas:
            content = qa.get('generated_content', '')
            if not content or len(content) < 20:
                continue

            system_message = (
                f"You are a research assistant classifying text.\n\n"
                f"Categories:\n{categories_str}\n\n"
                f"Based on the definitions above, classify the following content "
                f"into exactly ONE category.\n"
                f"Output ONLY the category name, nothing else."
            )
            user_message = f"Content: {content}\n\nCategory:"

            try:
                prompt_with_answer = make_prompt(tokenizer, system_message, user_message, category)
            except Exception:
                prompt_with_answer = f"[INST] {system_message}\n\n{user_message} [/INST] {category}"

            training_examples.append({"text": prompt_with_answer, "label": category, "source": "synthetic_qa"})

    for category, docs in synthetic_data['docs'].items():
        for doc in docs:
            content = doc.get('generated_doc', '')
            if not content or len(content) < 20:
                continue

            system_message = (
                f"You are a research assistant classifying text.\n\n"
                f"Categories:\n{categories_str}\n\n"
                f"Based on the definitions above, classify the following text "
                f"into exactly ONE category.\n"
                f"Output ONLY the category name, nothing else."
            )
            user_message = f"Text: {content}\n\nCategory:"

            try:
                prompt_with_answer = make_prompt(tokenizer, system_message, user_message, category)
            except Exception:
                prompt_with_answer = f"[INST] {system_message}\n\n{user_message} [/INST] {category}"

            training_examples.append({"text": prompt_with_answer, "label": category, "source": "synthetic_doc"})

    print(f"\nFormatted {len(training_examples)} training examples:")
    print(f"  From QA pairs: {sum(1 for e in training_examples if e['source'] == 'synthetic_qa')}")
    print(f"  From focal docs: {sum(1 for e in training_examples if e['source'] == 'synthetic_doc')}")

    from collections import Counter
    label_counts = Counter(e['label'] for e in training_examples)
    print(f"  Label distribution: {dict(label_counts)}")

    return training_examples


def evaluate_model(model, tokenizer, test_df, categories, labels, label_name="model", max_examples=None):
    if max_examples:
        test_df = test_df.head(max_examples)

    categories_str = "\n".join([f"{cat}: {defn}" for cat, defn in categories.items()])
    label_list_str = ", ".join(labels)

    y_true, y_pred = [], []

    print(f"\nEvaluating {label_name} on {len(test_df)} examples...")
    for _, row in test_df.iterrows():
        system_message = (
            f"You are a research assistant classifying text.\n\n"
            f"Categories:\n{categories_str}\n\n"
            f"Classify the following text into exactly ONE of: {label_list_str}\n"
            f"Output ONLY the label name, nothing else."
        )
        user_message = f"Text: {row['text']}\n\nCategory:"

        try:
            prompt = make_prompt(tokenizer, system_message, user_message)
        except Exception:
            prompt = f"[INST] {system_message}\n\n{user_message} [/INST]"

        raw = call_llm(prompt, model, tokenizer, max_new_tokens=20)
        raw_upper = raw.strip().upper()

        pred = "NON_COMPLIANT"
        for label in labels:
            if raw_upper.startswith(label) or raw_upper == label:
                pred = label
                break
        if pred == "NON_COMPLIANT":
            for label in labels:
                if label in raw_upper:
                    pred = label
                    break

        y_true.append(row['label'])
        y_pred.append(pred)

    valid = [(t, p) for t, p in zip(y_true, y_pred) if p != "NON_COMPLIANT"]
    if valid:
        yt, yp = zip(*valid)
        acc = accuracy_score(yt, yp)
        wf1 = f1_score(yt, yp, average='weighted', zero_division=0)
        mf1 = f1_score(yt, yp, average='macro', zero_division=0)
    else:
        acc = wf1 = mf1 = 0.0

    print(f"  Accuracy:    {acc:.4f}")
    print(f"  Weighted F1: {wf1:.4f}")
    print(f"  Macro F1:    {mf1:.4f}")
    print(f"  Non-compliant: {len(y_pred) - len(valid)}/{len(y_pred)}")

    return {"accuracy": acc, "weighted_f1": wf1, "macro_f1": mf1, "n_examples": len(test_df), "label": label_name}


def finetune_with_lora(model, tokenizer, training_examples, output_dir):
    print(f"\nSetting up LoRA fine-tuning...")
    print(f"  Rank: {LORA_R}")
    print(f"  Target modules: {TARGET_MODULES}")
    print(f"  Training examples: {len(training_examples)}")
    print(f"  Epochs: {NUM_EPOCHS}")

    lora_config = LoraConfig(
        r=LORA_R,
        target_modules=TARGET_MODULES,
        task_type=TaskType.CAUSAL_LM,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
    )

    model.gradient_checkpointing_enable()
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    train_dataset = Dataset.from_list([{"text": e["text"]} for e in training_examples])

    completion_tokens = "[/INST]"
    collator = DataCollatorForCompletionOnlyLM(completion_tokens, tokenizer=tokenizer)

    os.makedirs(output_dir, exist_ok=True)

    training_args = SFTConfig(
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION,
        warmup_steps=2,
        learning_rate=LEARNING_RATE,
        num_train_epochs=NUM_EPOCHS,
        warmup_ratio=0.05,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=5,
        output_dir=str(output_dir / "checkpoints"),
        optim="paged_adamw_8bit",
        seed=42,
        max_seq_length=4096,
        dataset_text_field="text",
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=train_dataset,
        tokenizer=tokenizer,
        data_collator=collator,
        args=training_args,
    )

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    print("\nStarting training...")
    trainer.train()
    print("Training complete.")

    model_save_path = output_dir / "lora_weights"
    trainer.model.save_pretrained(str(model_save_path))
    print(f"LoRA weights saved to {model_save_path}")

    return model


def main(args):
    dataset = args.dataset
    variant = args.variant
    print("=" * 80)
    print(f"SYNTHETIC FINE-TUNING EXPERIMENT — {dataset.upper()} — variant={variant}")
    print("Research question: Does fine-tuning on definition-aware synthetic data")
    print("improve performance and definition compliance?")
    print("Ablation: does including Clarification + Negative Clarification text")
    print("in the synthetic generation prompts change the outcome?")
    print("=" * 80)

    output_dir = RESULTS_DIR / f"{dataset}_synthetic_experiment_{variant}" / "finetuning"
    output_dir.mkdir(parents=True, exist_ok=True)
    synthetic_data_path = RESULTS_DIR / f"{dataset}_synthetic_experiment_{variant}" / "synthetic_data.json"

    print(f"\nLoading {dataset} dev set...")
    test_df = pd.read_csv(TRAIN_DEV_TEST_DIR / f"{dataset}_dev.csv")
    test_df = test_df.dropna(subset=["label"])
    if args.max_examples:
        test_df = test_df.head(args.max_examples)
    print(f"Dev set: {len(test_df)} examples")

    codebook_list, instruction_dict, _ = load_codebook(dataset)
    categories = build_categories_dict(codebook_list)

    dev_labels = set(test_df["label"].unique())
    categories = {k: v for k, v in categories.items() if k in dev_labels}
    labels = list(categories.keys())
    print(f"Categories ({len(labels)}): {labels}")

    print(f"\nLoading {MODEL_NAME} (4-bit quantization)...")
    model = load_model(MODEL_NAME, quantization=QUANTIZATION)
    tokenizer = load_tokenizer(MODEL_NAME)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.unk_token
    print("Model loaded.")

    print("\n" + "=" * 80)
    print("BASELINE EVALUATION (before fine-tuning)")
    print("=" * 80)

    baseline_results = evaluate_model(
        model, tokenizer, test_df, categories, labels,
        label_name="baseline_zero_shot", max_examples=args.max_examples
    )

    print("\n" + "=" * 80)
    print(f"LOADING SYNTHETIC TRAINING DATA (variant={variant})")
    print("=" * 80)

    synthetic_data = load_synthetic_data(synthetic_data_path)
    training_examples = format_synthetic_for_training(synthetic_data, tokenizer, categories)

    print("\n" + "=" * 80)
    print("LoRA FINE-TUNING ON SYNTHETIC DATA")
    print("=" * 80)

    model = finetune_with_lora(model, tokenizer, training_examples, output_dir)

    print("\n" + "=" * 80)
    print("POST-FINE-TUNING EVALUATION")
    print("=" * 80)

    finetuned_results = evaluate_model(
        model, tokenizer, test_df, categories, labels,
        label_name="finetuned_synthetic", max_examples=args.max_examples
    )

    print("\n" + "=" * 80)
    print("RESULTS COMPARISON")
    print("=" * 80)

    results = {
        "experiment": f"Synthetic LoRA Fine-tuning — {dataset.upper()} — {variant}",
        "dataset": dataset,
        "variant": variant,
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "config": {
            "model": MODEL_NAME,
            "lora_r": LORA_R,
            "target_modules": TARGET_MODULES,
            "num_epochs": NUM_EPOCHS,
            "learning_rate": LEARNING_RATE,
            "training_examples": len(training_examples),
            "synthetic_qas": synthetic_data['total_qas'],
            "synthetic_docs": synthetic_data['total_docs'],
            "variant": variant,
        },
        "baseline": {
            "accuracy": baseline_results['accuracy'],
            "weighted_f1": baseline_results['weighted_f1'],
            "macro_f1": baseline_results['macro_f1'],
        },
        "after_synthetic_finetuning": {
            "accuracy": finetuned_results['accuracy'],
            "weighted_f1": finetuned_results['weighted_f1'],
            "macro_f1": finetuned_results['macro_f1'],
        },
        "deltas": {
            "accuracy": finetuned_results['accuracy'] - baseline_results['accuracy'],
            "weighted_f1": finetuned_results['weighted_f1'] - baseline_results['weighted_f1'],
            "macro_f1": finetuned_results['macro_f1'] - baseline_results['macro_f1'],
        },
        "key_finding": (
            "Synthetic LoRA fine-tuning improved accuracy"
            if finetuned_results['accuracy'] > baseline_results['accuracy']
            else "Synthetic LoRA fine-tuning did not improve accuracy on this sample"
        ),
    }

    print("\nSummary:")
    print(f"  Variant:                {variant}")
    print(f"  Baseline accuracy:      {baseline_results['accuracy']:.4f}")
    print(f"  Fine-tuned accuracy:    {finetuned_results['accuracy']:.4f}")
    print(f"  Delta:                  {results['deltas']['accuracy']:+.4f}")
    print(f"  Baseline wF1:           {baseline_results['weighted_f1']:.4f}")
    print(f"  Fine-tuned wF1:         {finetuned_results['weighted_f1']:.4f}")
    print(f"  Delta:                  {results['deltas']['weighted_f1']:+.4f}")

    results_file = output_dir / "finetuning_results.json"
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n✓ Results saved to {results_file}")

    print("\n" + "=" * 80)
    print("FINE-TUNING EXPERIMENT COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, choices=["bfrs", "manifestos", "ccc"])
    parser.add_argument("--variant", type=str, default="no_clarification",
                        choices=["with_clarification", "no_clarification"],
                        help="Which synthetic data variant to fine-tune on "
                             "(must match generate_synthetic_data.py --variant)")
    parser.add_argument("--max-examples", type=int, default=50,
                        help="Max dev examples to evaluate (default: 50)")
    args = parser.parse_args()
    main(args)
