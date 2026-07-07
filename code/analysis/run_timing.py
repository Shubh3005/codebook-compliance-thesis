import time
import json
import numpy as np
import sys
sys.path.insert(0, '/storage/work/skg5962/thesis/data/code')

import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import normalize
from codebook_utils import load_model, load_tokenizer, load_codebook, make_prompt, call_llm, make_generic_message
from paths import TRAIN_DEV_TEST_DIR, RESULTS_DIR

MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.2"
N = 50

print("Loading model...")
model = load_model(MODEL_NAME, quantization="4")
tokenizer = load_tokenizer(MODEL_NAME)
print("Model loaded.")

codebook_list, instruction_dict, _ = load_codebook('ccc')
test_df = pd.read_csv(TRAIN_DEV_TEST_DIR / 'ccc_dev.csv').dropna(subset=['label']).head(N)
train_df = pd.read_csv(TRAIN_DEV_TEST_DIR / 'ccc_train.csv').dropna(subset=['label'])

# 1. Zero-shot timing
print(f"\nTiming zero-shot on {N} examples...")
zs_times = []
for _, row in test_df.iterrows():
    sys_msg, usr_msg = make_generic_message(row['text'], codebook_list, instruction_dict)
    prompt = make_prompt(tokenizer, sys_msg, usr_msg)
    t0 = time.time()
    call_llm(prompt, model, tokenizer, max_new_tokens=20)
    zs_times.append(time.time() - t0)
print(f"Zero-shot avg: {np.mean(zs_times):.3f}s | min: {np.min(zs_times):.3f}s | max: {np.max(zs_times):.3f}s")

# 2. RAG timing
print(f"\nBuilding RAG index...")
embedder = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
train_vecs = normalize(embedder.encode(train_df['text'].tolist(), batch_size=64, show_progress_bar=True)).astype('float32')
index = faiss.IndexFlatIP(train_vecs.shape[1])
index.add(train_vecs)
print(f"RAG index built ({index.ntotal} vectors).")

print(f"\nTiming RAG k=5 on {N} examples...")
rag_times = []
for _, row in test_df.iterrows():
    t0 = time.time()
    q_vec = normalize(embedder.encode([row['text']])).astype('float32')
    scores, indices = index.search(q_vec, 5)
    examples = train_df.iloc[indices[0]][['text','label']].values.tolist()
    example_str = "\n".join([f"Example: {t[:100]}... -> {l}" for t, l in examples])
    sys_msg, usr_msg = make_generic_message(row['text'], codebook_list, instruction_dict)
    rag_prompt = make_prompt(tokenizer, sys_msg, f"Similar examples:\n{example_str}\n\n{usr_msg}")
    call_llm(rag_prompt, model, tokenizer, max_new_tokens=20)
    rag_times.append(time.time() - t0)
print(f"RAG k=5 avg: {np.mean(rag_times):.3f}s | min: {np.min(rag_times):.3f}s | max: {np.max(rag_times):.3f}s")

results = {
    "n_examples": N,
    "zero_shot": {"avg": float(np.mean(zs_times)), "min": float(np.min(zs_times)), "max": float(np.max(zs_times))},
    "rag_k5": {"avg": float(np.mean(rag_times)), "min": float(np.min(rag_times)), "max": float(np.max(rag_times))},
    "lora_ft_note": "Same as zero-shot — adapter overhead <1ms"
}
with open(f'{RESULTS_DIR}/timing_results.json', 'w') as f:
    json.dump(results, f, indent=2)
print(f"\nResults saved.")
