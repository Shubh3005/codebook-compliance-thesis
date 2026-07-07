import json, os, sys, random, datetime
from pathlib import Path
import pandas as pd
import torch

sys.path.insert(0, '/storage/work/skg5962/thesis/data/code')
from codebook_utils import load_model, load_tokenizer, load_codebook, make_prompt, call_llm
from paths import RESULTS_DIR, TRAIN_DEV_TEST_DIR

random.seed(42)
torch.manual_seed(42)

MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.2"
NUM_QAS = 30
NUM_DOCS = 15
CCC_LABELS = ["PROTEST","RALLY","DEMONSTRATION","MARCH","CARAVAN","BICYCLE_RIDE","DIRECT_ACTION","COUNTER_PROTEST"]

def generate_qas(category, definition, clarification, examples, model, tokenizer, n):
    has_clar = bool(clarification)
    clar_line = f"\nClarification: {clarification}" if has_clar else ""
    results = []
    for i in range(n):
        ex = random.choice(examples) if examples else "Activists gathered."
        templates = [
            f"Category: {category}\nDefinition: {definition}{clar_line}\n\nWrite a 3-sentence NEWS ARTICLE satisfying the definition{'and clarification' if has_clar else ''}.\nDo NOT use '{category}'. Output ONLY the text.",
            f"Category: {category}\nDefinition: {definition}{clar_line}\n\nGenerate a Q&A testing understanding of {'the clarification' if has_clar else 'the definition'}:\nFormat:\nQ: [question]\nA: [answer]",
            f"Category: {category}\nDefinition: {definition}{clar_line}\n\nWrite a 2-sentence story clearly exemplifying '{category}'.\nFormat:\nStory: [story]\nKey elements: [elements]",
            f"Category: {category}\nDefinition: {definition}{clar_line}\n\nRewrite to more clearly exemplify '{category}':\nOriginal: {ex[:300]}\n\nOutput ONLY the rewritten text.",
            f"Write a SOCIAL MEDIA POST about a {category}.\nDefinition: {definition}{clar_line}\nOutput ONLY the post.",
            f"Write a 3-sentence ACADEMIC EXCERPT about a {category}.\nDefinition: {definition}{clar_line}\nOutput ONLY the text.",
        ]
        system = "You are a research assistant creating training data for political event classification."
        try:
            prompt = make_prompt(tokenizer, system, templates[i % 6])
        except:
            prompt = f"[INST] {system}\n\n{templates[i % 6]} [/INST]"
        out = call_llm(prompt, model, tokenizer, max_new_tokens=250, do_sample=True, temperature=0.8, top_p=0.9, seed=42+i)
        if out and len(out.strip()) > 20:
            results.append({"category": category, "generated_content": out.strip(),
                           "template_idx": i%6, "has_clarification": has_clar,
                           "method": "mistral_7b_with_clarification", "variant": "with_clarification_and_examples"})
    return results

def generate_docs(category, definition, clarification, examples, model, tokenizer, n):
    has_clar = bool(clarification)
    results = []
    for i in range(n):
        ex = random.choice(examples) if examples else "Activists gathered."
        clar_line = f"\nClarification to satisfy: {clarification}" if has_clar else ""
        template = f"Category: {category}\nDefinition: {definition}{clar_line}\n\nRewrite to more clearly exemplify '{category}'.\n{'Make clarification elements explicit.' if has_clar else ''}\nDo NOT use '{category}'.\n\nOriginal: {ex[:400]}\n\nRewritten:"
        system = "You are a research assistant creating training data for political event classification."
        try:
            prompt = make_prompt(tokenizer, system, template)
        except:
            prompt = f"[INST] {system}\n\n{template} [/INST]"
        out = call_llm(prompt, model, tokenizer, max_new_tokens=200, do_sample=True, temperature=0.85, top_p=0.95, seed=142+i)
        if out and len(out.strip()) > 20:
            results.append({"category": category, "original_example": ex[:400],
                           "generated_doc": out.strip(), "has_clarification": has_clar,
                           "method": "focal_rewrite_with_clarification", "variant": "with_clarification_and_examples"})
    return results

print("="*70)
print("CCC SYNTHETIC DATA — WITH CLARIFICATIONS + REAL EXAMPLES")
print("="*70)

output_dir = RESULTS_DIR / "ccc_synthetic_experiment_with_clarification_examples"
output_dir.mkdir(parents=True, exist_ok=True)

train_df = pd.read_csv(TRAIN_DEV_TEST_DIR / "ccc_train.csv")
train_df = train_df.dropna(subset=["label"])
print(f"Train: {len(train_df)} examples")

codebook_list, _, _ = load_codebook("ccc")
categories = {}
for entry in codebook_list:
    label = entry.get("Label")
    if label in CCC_LABELS:
        categories[label] = {"definition": entry.get("Definition",""), "clarification": entry.get("Clarification","")}

category_examples = {cat: train_df[train_df['label']==cat]['text'].tolist()[:20] for cat in CCC_LABELS}

for cat in CCC_LABELS:
    print(f"  {cat}: clar={'YES' if categories[cat]['clarification'] else 'NO'}, ex={len(category_examples[cat])}")

print(f"\nLoading {MODEL_NAME}...")
model = load_model(MODEL_NAME, quantization="4")
tokenizer = load_tokenizer(MODEL_NAME)
print("Model loaded.")

print("\nGENERATING QAs...")
synthetic_qas = {}
for cat in CCC_LABELS:
    print(f"\n  [{CCC_LABELS.index(cat)+1}/8] {cat}...")
    synthetic_qas[cat] = generate_qas(cat, categories[cat]["definition"], categories[cat]["clarification"], category_examples[cat], model, tokenizer, NUM_QAS)
    print(f"    → {len(synthetic_qas[cat])} QAs")

total_qas = sum(len(v) for v in synthetic_qas.values())

print("\nGENERATING DOCS...")
synthetic_docs = {}
for cat in CCC_LABELS:
    if not category_examples[cat]:
        print(f"  {cat} — SKIP")
        synthetic_docs[cat] = []
        continue
    print(f"\n  [{CCC_LABELS.index(cat)+1}/8] {cat}...")
    synthetic_docs[cat] = generate_docs(cat, categories[cat]["definition"], categories[cat]["clarification"], category_examples[cat], model, tokenizer, NUM_DOCS)
    print(f"    → {len(synthetic_docs[cat])} docs")

total_docs = sum(len(v) for v in synthetic_docs.values())
print(f"\nTotal QAs: {total_qas}, Docs: {total_docs}, Total: {total_qas+total_docs}")

output = {"dataset":"ccc","variant":"with_clarification_and_examples","generation_model":MODEL_NAME,
          "generation_method":"mistral_7b_with_clarification","qas":synthetic_qas,"docs":synthetic_docs,
          "total_qas":total_qas,"total_docs":total_docs,"total_examples":total_qas+total_docs,
          "timestamp":datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
with open(output_dir/"synthetic_data.json",'w') as f:
    json.dump(output, f, indent=2)
print(f"Saved to {output_dir}/synthetic_data.json")
