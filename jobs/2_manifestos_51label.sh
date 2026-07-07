#!/bin/bash
#SBATCH --job-name=manifestos_51label
#SBATCH --partition=standard
#SBATCH --gres=gpu:v100:1
#SBATCH --mem=40G
#SBATCH --time=06:00:00
#SBATCH --output=/storage/work/skg5962/thesis/logs/%x_%j.out
#SBATCH --error=/storage/work/skg5962/thesis/logs/%x_%j.err

export HF_HOME=/storage/work/skg5962/.cache/huggingface
export TRANSFORMERS_CACHE=/storage/work/skg5962/.cache/huggingface
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

module load anaconda3
source activate codebook-llm
cd /storage/work/skg5962/thesis/

python3 - << 'PYEOF'
import os, sys, json, time
import pandas as pd
import torch
from pathlib import Path
from sklearn.metrics import f1_score, classification_report

sys.path.insert(0, '/storage/work/skg5962/thesis/data/code')
from codebook_utils import load_model, load_tokenizer, load_codebook, make_prompt
from paths import TRAIN_DEV_TEST_DIR, RESULTS_DIR

dev_df = pd.read_csv(TRAIN_DEV_TEST_DIR / 'manifestos_dev.csv')
dev_df = dev_df.dropna(subset=['label'])
used_labels = sorted(dev_df['label'].unique())
print(f"Dev: {len(dev_df)} examples, {len(used_labels)} labels")

codebook_list, _, _ = load_codebook('manifestos')
codebook_filtered = [e for e in codebook_list if e.get('Label') in used_labels]
print(f"Filtered codebook: {len(codebook_filtered)} entries")

def build_prompt(tokenizer, codebook_filtered, text):
    categories_str = "\n".join([f"{e['Label']}: {e.get('Definition','')}" for e in codebook_filtered])
    label_list = ", ".join([e['Label'] for e in codebook_filtered])
    system = (f"You are a research assistant classifying political party manifesto statements.\n\n"
              f"Categories:\n{categories_str}\n\n"
              f"Classify into exactly ONE of: {label_list}\nOutput ONLY the label name.")
    user = f"Text: {text}\n\nLabel:"
    try:
        return make_prompt(tokenizer, system, user)
    except:
        return f"[INST] {system}\n\n{user} [/INST]"

print("\nLoading model...")
model = load_model("mistralai/Mistral-7B-Instruct-v0.2")
tokenizer = load_tokenizer("mistralai/Mistral-7B-Instruct-v0.2")
print("Model loaded.")

y_true, y_pred = [], []
t0 = time.time()
for i, (_, row) in enumerate(dev_df.iterrows()):
    prompt = build_prompt(tokenizer, codebook_filtered, str(row['text']))
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=20, temperature=0.0,
                                  do_sample=False, pad_token_id=tokenizer.eos_token_id)
    new_tokens = outputs[0][inputs['input_ids'].shape[1]:]
    raw = tokenizer.decode(new_tokens, skip_special_tokens=True).strip().upper()
    pred = "NON_COMPLIANT"
    for label in used_labels:
        if raw.startswith(label.upper()) or raw == label.upper():
            pred = label; break
    if pred == "NON_COMPLIANT":
        for label in used_labels:
            if label.upper() in raw:
                pred = label; break
    y_true.append(row['label'])
    y_pred.append(pred)
    if (i+1) % 100 == 0:
        elapsed = time.time() - t0
        rate = (i+1)/elapsed
        print(f"  [{i+1}/{len(dev_df)}] {rate:.1f} ex/s, ~{(len(dev_df)-i-1)/rate/60:.0f}min left")

valid = [p != "NON_COMPLIANT" for p in y_pred]
yt = [t for t,v in zip(y_true,valid) if v]
yp = [p for p,v in zip(y_pred,valid) if v]
n, nv = len(y_true), len(yt)
wf1 = f1_score(yt, yp, average='weighted', labels=used_labels, zero_division=0) if nv > 0 else 0.0
mf1 = f1_score(yt, yp, average='macro', labels=used_labels, zero_division=0) if nv > 0 else 0.0

print(f"\n{'='*60}")
print(f"MANIFESTOS ZERO-SHOT (51 labels)")
print(f"Total: {n} | Compliant: {nv} ({nv/n:.1%})")
print(f"Weighted F1: {wf1:.4f}")
print(f"Macro F1:    {mf1:.4f}")

out_dir = RESULTS_DIR / 'manifestos_51label_zeroshot'
out_dir.mkdir(parents=True, exist_ok=True)
with open(out_dir / 'results.json', 'w') as f:
    json.dump({"method": "zero_shot_51_labels", "dataset": "manifestos",
               "n_labels": len(used_labels), "n": n, "n_compliant": nv,
               "weighted_f1": wf1, "macro_f1": mf1,
               "predictions": [{"true": t, "pred": p} for t,p in zip(y_true,y_pred)]}, f, indent=2)
print(f"Saved to {out_dir}/results.json")
PYEOF
