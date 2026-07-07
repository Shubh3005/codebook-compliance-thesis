#!/bin/bash
#SBATCH --job-name=ccc_compliance_eval
#SBATCH --partition=standard
#SBATCH --gres=gpu:v100:1
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --output=/storage/work/skg5962/thesis/logs/%x_%j.out
#SBATCH --error=/storage/work/skg5962/thesis/logs/%x_%j.err

export HF_HOME=/storage/work/skg5962/.cache/huggingface
export TRANSFORMERS_CACHE=/storage/work/skg5962/.cache/huggingface
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

module load anaconda3
source activate codebook-llm
cd /storage/work/skg5962/thesis/

python3 - << 'PYEOF'
import sys, json, time
from pathlib import Path
import pandas as pd
import torch
from sklearn.metrics import f1_score, classification_report
from peft import PeftModel

sys.path.insert(0, '/storage/work/skg5962/thesis/data/code')
from codebook_utils import load_model, load_tokenizer, load_codebook, make_prompt
from paths import TRAIN_DEV_TEST_DIR, RESULTS_DIR

LORA_PATH = '/storage/work/skg5962/thesis/data/results/compliance_penalty_ccc/lora_weights'
CCC_LABELS = ["PROTEST","RALLY","DEMONSTRATION","MARCH","CARAVAN","BICYCLE_RIDE","DIRECT_ACTION","COUNTER_PROTEST"]
ZERO_SHOT_BASELINE = 0.6494

dev_df = pd.read_csv(TRAIN_DEV_TEST_DIR / 'ccc_dev.csv').dropna(subset=['label'])
print(f"Dev: {len(dev_df)} examples")

codebook_list, _, _ = load_codebook('ccc')
categories_str = "\n".join([f"{e['Label']}: {e.get('Definition','')}" for e in codebook_list if e.get('Label') in CCC_LABELS])
label_list = ", ".join(CCC_LABELS)

def build_prompt(tokenizer, text):
    system = (f"You are a research assistant classifying protest events.\n\n"
              f"Categories:\n{categories_str}\n\n"
              f"Classify into exactly ONE of: {label_list}\nOutput ONLY the label name.")
    user = f"Text: {text}\n\nLabel:"
    try: return make_prompt(tokenizer, system, user)
    except: return f"[INST] {system}\n\n{user} [/INST]"

print("Loading base model...")
base_model = load_model("mistralai/Mistral-7B-Instruct-v0.2")
tokenizer = load_tokenizer("mistralai/Mistral-7B-Instruct-v0.2")
print(f"Loading compliance penalty LoRA from: {LORA_PATH}")
model = PeftModel.from_pretrained(base_model, LORA_PATH)
model.eval()
print("Model loaded.")

y_true, y_pred = [], []
t0 = time.time()
for i, (_, row) in enumerate(dev_df.iterrows()):
    prompt = build_prompt(tokenizer, str(row['text']))
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=20, temperature=0.0,
                                  do_sample=False, pad_token_id=tokenizer.eos_token_id)
    new_tokens = outputs[0][inputs['input_ids'].shape[1]:]
    raw = tokenizer.decode(new_tokens, skip_special_tokens=True).strip().upper()
    pred = "NON_COMPLIANT"
    for label in CCC_LABELS:
        if raw.startswith(label) or raw == label: pred = label; break
    if pred == "NON_COMPLIANT":
        for label in CCC_LABELS:
            if label in raw: pred = label; break
    y_true.append(row['label']); y_pred.append(pred)
    if (i+1) % 100 == 0:
        rate = (i+1)/(time.time()-t0)
        print(f"  [{i+1}/{len(dev_df)}] {rate:.1f} ex/s, ~{(len(dev_df)-i-1)/rate/60:.0f}min left")

valid = [p != "NON_COMPLIANT" for p in y_pred]
yt = [t for t,v in zip(y_true,valid) if v]
yp = [p for p,v in zip(y_pred,valid) if v]
n, nv = len(y_true), len(yt)
wf1 = f1_score(yt, yp, average='weighted', labels=CCC_LABELS, zero_division=0) if nv > 0 else 0.0
mf1 = f1_score(yt, yp, average='macro', labels=CCC_LABELS, zero_division=0) if nv > 0 else 0.0

print(f"\n{'='*60}")
print(f"COMPLIANCE PENALTY FT — FIXED EVAL")
print(f"Total: {n} | Compliant: {nv} ({nv/n:.1%})")
print(f"Weighted F1: {wf1:.4f}  baseline: {ZERO_SHOT_BASELINE:.4f}")
print(f"Delta:       {wf1-ZERO_SHOT_BASELINE:+.4f}")
print(f"\n{classification_report(yt, yp, labels=CCC_LABELS, zero_division=0)}")

out_dir = Path('/storage/work/skg5962/thesis/data/results/compliance_penalty_ccc')
results = {"experiment": "Compliance Penalty FT CCC FIXED EVAL", "lora_path": LORA_PATH,
           "n": n, "n_compliant": nv, "weighted_f1": wf1, "macro_f1": mf1,
           "baseline": ZERO_SHOT_BASELINE, "delta": round(wf1-ZERO_SHOT_BASELINE, 4),
           "predictions": [{"true": t, "pred": p} for t,p in zip(y_true,y_pred)]}
with open(out_dir/'compliance_penalty_eval_fixed.json','w') as f:
    json.dump(results, f, indent=2)
print(f"Saved to {out_dir}/compliance_penalty_eval_fixed.json")
PYEOF
