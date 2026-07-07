import sys
sys.path.insert(0, '/storage/work/skg5962/thesis/data/code')

import pandas as pd
from peft import PeftModel
from codebook_utils import load_model, load_tokenizer, load_codebook, make_prompt, call_llm

MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.2"
LORA_PATH = "/storage/work/skg5962/thesis/data/results/ccc_synthetic_experiment_no_clarification_with_clarification_examples/finetuning/lora_weights"

print("Loading base model + tokenizer...")
model = load_model(MODEL_NAME)
tokenizer = load_tokenizer(MODEL_NAME)

print("Loading LoRA weights...")
model = PeftModel.from_pretrained(model, LORA_PATH)
model.eval()

codebook_list, _, _ = load_codebook("ccc")
categories = {e["Label"]: e.get("Definition", "") for e in codebook_list if e.get("Label")}
labels = list(categories.keys())
categories_str = "\n".join([f"{cat}: {defn}" for cat, defn in categories.items()])
label_list_str = ", ".join(labels)

test_df = pd.read_csv("/storage/work/skg5962/thesis/data/data/train_dev_test/ccc_dev.csv")
test_df = test_df.dropna(subset=["label"]).head(10)

for i, row in test_df.iterrows():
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
    print(f"\n--- Example {i} ---")
    print(f"True label: {row['label']}")
    print(f"RAW OUTPUT: {repr(raw)}")
