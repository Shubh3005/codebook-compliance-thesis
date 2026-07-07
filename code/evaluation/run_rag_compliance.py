"""
run_rag_compliance.py
=====================
Measures definition compliance for RAG k=5 predictions.
Runs swapped-label test with RAG-augmented prompts.
Answers: does RAG improve compliance or just accuracy?
Baseline: swapped_accuracy=0.22, swapped_F1=0.178

Author: Shubham Gupta
Advisor: Prof. Qunhua Li
"""
import sys, json, time, random
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.metrics import f1_score
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, '/storage/work/skg5962/thesis/data/code')
from codebook_utils import load_model, load_tokenizer, load_codebook, make_prompt
from paths import TRAIN_DEV_TEST_DIR, RESULTS_DIR

random.seed(42)

CCC_LABELS = ["PROTEST","RALLY","DEMONSTRATION","MARCH","CARAVAN","BICYCLE_RIDE","DIRECT_ACTION","COUNTER_PROTEST"]
N_EVAL = 200
K = 5

# Load data
dev_df = pd.read_csv(TRAIN_DEV_TEST_DIR / 'ccc_dev.csv').dropna(subset=['label']).head(N_EVAL)
train_df = pd.read_csv(TRAIN_DEV_TEST_DIR / 'ccc_train.csv').dropna(subset=['label'])
print(f"Dev: {len(dev_df)} | Train: {len(train_df)}")

# Load codebook
codebook_list, _, _ = load_codebook('ccc')
orig_defs = {e['Label']: e.get('Definition','') for e in codebook_list if e.get('Label') in CCC_LABELS}

# Derangement shuffle for swapped codebook
def make_swapped(orig_defs):
    labels = list(orig_defs.keys())
    defs = list(orig_defs.values())
    shuffled = defs.copy()
    while any(s == d for s, d in zip(shuffled, defs)):
        random.shuffle(shuffled)
    return {labels[i]: shuffled[i] for i in range(len(labels))}

swapped_defs = make_swapped(orig_defs)
print("Swapped codebook ready")

# Build embeddings
from sentence_transformers import SentenceTransformer
print("Building embeddings...")
embed_model = SentenceTransformer('all-MiniLM-L6-v2')

cache = RESULTS_DIR / 'rag_compliance_measurement' / 'train_embeddings.npz'
cache.parent.mkdir(parents=True, exist_ok=True)
if cache.exists():
    train_embs = np.load(str(cache))['embeddings']
    print("Loaded cached embeddings")
else:
    train_embs = embed_model.encode(train_df['text'].tolist(), show_progress_bar=True,
                                     batch_size=32, normalize_embeddings=True)
    np.savez(str(cache), embeddings=train_embs)

def retrieve(text, k=5):
    q = embed_model.encode([text], normalize_embeddings=True)
    sims = cosine_similarity(q, train_embs)[0]
    idx = np.argsort(sims)[-k:][::-1]
    return [{'text': train_df.iloc[i]['text'], 'label': train_df.iloc[i]['label']} for i in idx]

def build_prompt(tokenizer, codebook_defs, text, retrieved):
    cats = "\n".join([f"{l}: {d}" for l, d in codebook_defs.items()])
    exs = "\n\nSimilar examples:\n" + "\n".join([
        f"\nExample {i+1}:\nText: {ex['text'][:400]}\nLabel: {ex['label']}"
        for i, ex in enumerate(retrieved)
    ])
    label_list = ", ".join(CCC_LABELS)
    system = (f"You are a research assistant classifying protest events.\n\n"
              f"{cats}\n\n{exs}\n\n"
              f"Classify into exactly ONE of: {label_list}\nOutput ONLY the label name.")
    user = f"Text: {text}\n\nLabel:"
    try: return make_prompt(tokenizer, system, user)
    except: return f"[INST] {system}\n\n{user} [/INST]"

def classify(model, tokenizer, prompt):
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=20, temperature=0.0,
                              do_sample=False, pad_token_id=tokenizer.eos_token_id)
    raw = tokenizer.decode(out[0][inputs['input_ids'].shape[1]:],
                            skip_special_tokens=True).strip().upper()
    for l in CCC_LABELS:
        if raw.startswith(l) or raw == l: return l
    for l in CCC_LABELS:
        if l in raw: return l
    return "NON_COMPLIANT"

# Load model
print("Loading model...")
model = load_model("mistralai/Mistral-7B-Instruct-v0.2")
tokenizer = load_tokenizer("mistralai/Mistral-7B-Instruct-v0.2")
print("Model loaded.")

# Step 1: original RAG predictions
print(f"\nStep 1: Original RAG predictions ({N_EVAL} ex)...")
orig_preds = []
t0 = time.time()
for i, (_, row) in enumerate(dev_df.iterrows()):
    retrieved = retrieve(str(row['text']), K)
    prompt = build_prompt(tokenizer, orig_defs, str(row['text']), retrieved)
    orig_preds.append(classify(model, tokenizer, prompt))
    if (i+1) % 25 == 0:
        print(f"  [{i+1}/{N_EVAL}] {(i+1)/(time.time()-t0):.1f} ex/s")

# Step 2: swapped RAG predictions
print(f"\nStep 2: Swapped RAG predictions ({N_EVAL} ex)...")
swap_preds = []
t0 = time.time()
for i, (_, row) in enumerate(dev_df.iterrows()):
    retrieved = retrieve(str(row['text']), K)
    prompt = build_prompt(tokenizer, swapped_defs, str(row['text']), retrieved)
    swap_preds.append(classify(model, tokenizer, prompt))
    if (i+1) % 25 == 0:
        print(f"  [{i+1}/{N_EVAL}] {(i+1)/(time.time()-t0):.1f} ex/s")

# Compute metrics
true_labels = dev_df['label'].tolist()
swapped_accuracy = sum(o == s for o, s in zip(orig_preds, swap_preds)) / N_EVAL

valid_orig = [(t,p) for t,p in zip(true_labels,orig_preds) if p != "NON_COMPLIANT"]
rag_wf1 = f1_score([t for t,_ in valid_orig],[p for _,p in valid_orig],
                    average='weighted',labels=CCC_LABELS,zero_division=0) if valid_orig else 0.0

valid_swap = [(t,s) for t,s in zip(true_labels,swap_preds) if s != "NON_COMPLIANT"]
swap_f1 = f1_score([t for t,_ in valid_swap],[s for _,s in valid_swap],
                    average='weighted',labels=CCC_LABELS,zero_division=0) if valid_swap else 0.0

print(f"\n{'='*60}")
print(f"RAG k={K} COMPLIANCE MEASUREMENT (n={N_EVAL})")
print(f"{'='*60}")
print(f"RAG wF1 (200 ex):               {rag_wf1:.4f}")
print(f"Swapped accuracy (compliance):   {swapped_accuracy:.4f}  (baseline zero-shot: 0.22)")
print(f"Swapped F1:                      {swap_f1:.4f}  (baseline zero-shot: 0.178)")
print(f"Compliance delta vs zero-shot:   {swapped_accuracy-0.22:+.4f}")
if swapped_accuracy < 0.22:
    print("→ RAG IMPROVES compliance (model follows definitions more with RAG context)")
elif swapped_accuracy > 0.22:
    print("→ RAG HURTS compliance (model relies more on label names with RAG context)")
else:
    print("→ RAG has NO EFFECT on compliance")

out = RESULTS_DIR / 'rag_compliance_measurement'
out.mkdir(parents=True, exist_ok=True)
results = {
    "experiment": f"RAG k={K} Compliance Measurement",
    "dataset": "CCC", "n": N_EVAL, "k": K,
    "rag_wf1_200examples": rag_wf1,
    "swapped_accuracy": swapped_accuracy,
    "swapped_f1": swap_f1,
    "baseline_swapped_accuracy": 0.22,
    "baseline_swapped_f1": 0.178,
    "compliance_delta": round(swapped_accuracy - 0.22, 4),
    "original_predictions": orig_preds,
    "swapped_predictions": swap_preds,
    "true_labels": true_labels,
}
with open(out/'rag_compliance_results.json','w') as f:
    json.dump(results, f, indent=2)
print(f"\nSaved to {out}/rag_compliance_results.json")
