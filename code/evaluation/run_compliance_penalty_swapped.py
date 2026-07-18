import sys, json, time, random
import pandas as pd
import torch
from sklearn.metrics import f1_score
from peft import PeftModel

sys.path.insert(0, '/storage/work/skg5962/thesis/data/code')
from codebook_utils import load_model, load_tokenizer, load_codebook, make_prompt
from paths import TRAIN_DEV_TEST_DIR, RESULTS_DIR

random.seed(42)
LORA_PATH = '/storage/work/skg5962/thesis/data/results/compliance_penalty_ccc/lora_weights'
CCC_LABELS = ["PROTEST","RALLY","DEMONSTRATION","MARCH","CARAVAN","BICYCLE_RIDE","DIRECT_ACTION","COUNTER_PROTEST"]
N_EVAL = 200

dev_df = pd.read_csv(TRAIN_DEV_TEST_DIR / 'ccc_dev.csv').dropna(subset=['label']).head(N_EVAL)
codebook_list, _, _ = load_codebook('ccc')
orig_defs = {e['Label']: e.get('Definition','') for e in codebook_list if e.get('Label') in CCC_LABELS}

def make_swapped(orig_defs):
    labels, defs = list(orig_defs.keys()), list(orig_defs.values())
    shuffled = defs.copy()
    while any(s == d for s, d in zip(shuffled, defs)):
        random.shuffle(shuffled)
    return {labels[i]: shuffled[i] for i in range(len(labels))}

swapped_defs = make_swapped(orig_defs)

def build_prompt(tokenizer, defs, text):
    cats = "\n".join([f"{l}: {d}" for l, d in defs.items()])
    system = (f"You are a research assistant classifying protest events.\n\nCategories:\n{cats}\n\n"
              f"Classify into exactly ONE of: {', '.join(CCC_LABELS)}\nOutput ONLY the label name.")
    try: return make_prompt(tokenizer, system, f"Text: {text}\n\nLabel:")
    except: return f"[INST] {system}\n\nText: {text}\n\nLabel: [/INST]"

def classify(model, tokenizer, prompt):
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=20, temperature=0.0,
                              do_sample=False, pad_token_id=tokenizer.eos_token_id)
    raw = tokenizer.decode(out[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip().upper()
    for l in CCC_LABELS:
        if raw.startswith(l) or raw == l: return l
    for l in CCC_LABELS:
        if l in raw: return l
    return "NON_COMPLIANT"

print("Loading compliance penalty LoRA...")
base = load_model("mistralai/Mistral-7B-Instruct-v0.2")
tokenizer = load_tokenizer("mistralai/Mistral-7B-Instruct-v0.2")
model = PeftModel.from_pretrained(base, LORA_PATH)
model.eval()
print("Model loaded.")

orig_preds, swap_preds = [], []
for step, defs, preds in [("Original", orig_defs, orig_preds), ("Swapped", swapped_defs, swap_preds)]:
    print(f"\n{step} predictions...")
    t0 = time.time()
    for i, (_, row) in enumerate(dev_df.iterrows()):
        preds.append(classify(model, tokenizer, build_prompt(tokenizer, defs, str(row['text']))))
        if (i+1) % 50 == 0: print(f"  [{i+1}/{N_EVAL}] {(i+1)/(time.time()-t0):.1f} ex/s")

true_labels = dev_df['label'].tolist()
swapped_acc = sum(o == s for o, s in zip(orig_preds, swap_preds)) / N_EVAL
valid = [(t,p) for t,p in zip(true_labels,orig_preds) if p != "NON_COMPLIANT"]
wf1 = f1_score([t for t,_ in valid],[p for _,p in valid], average='weighted', labels=CCC_LABELS, zero_division=0) if valid else 0.0
valid_s = [(t,s) for t,s in zip(true_labels,swap_preds) if s != "NON_COMPLIANT"]
swap_f1 = f1_score([t for t,_ in valid_s],[s for _,s in valid_s], average='weighted', labels=CCC_LABELS, zero_division=0) if valid_s else 0.0

compliance = 1 - swapped_acc
compliance_zero_shot = 1 - 0.22
compliance_rag = 1 - 0.845

print(f"\n{'='*60}")
print(f"COMPLIANCE PENALTY FT — SWAPPED LABEL TEST (n={N_EVAL})")
print(f"wF1 original:                  {wf1:.4f}")
print(f"Swapped accuracy (raw):        {swapped_acc:.4f}  (zero-shot: 0.22, RAG: 0.845)")
print(f"Compliance (1 - swapped_acc):  {compliance:.4f}  (zero-shot: {compliance_zero_shot:.4f}, RAG: {compliance_rag:.4f})")
print(f"Swapped F1:                    {swap_f1:.4f}  (zero-shot: 0.178)")
print(f"Compliance delta vs zero-shot: {compliance-compliance_zero_shot:+.4f}")
print(f"Compliance delta vs RAG:       {compliance-compliance_rag:+.4f}")
if compliance > compliance_zero_shot: print("→ COMPLIANCE PENALTY FT IMPROVES compliance vs zero-shot ✓")
elif compliance > compliance_rag: print("→ Better than RAG, worse than zero-shot")
else: print("→ No compliance improvement over RAG")

out = RESULTS_DIR / 'compliance_penalty_ccc'
with open(out / 'compliance_penalty_swapped_results.json', 'w') as f:
    json.dump({"swapped_accuracy": swapped_acc, "compliance": compliance, "swapped_f1": swap_f1, "wf1_original": wf1,
               "compliance_delta_vs_zero_shot": round(compliance-compliance_zero_shot,4),
               "compliance_delta_vs_rag": round(compliance-compliance_rag,4),
               "original_predictions": orig_preds, "swapped_predictions": swap_preds,
               "true_labels": true_labels}, f, indent=2)
print(f"Saved.")
