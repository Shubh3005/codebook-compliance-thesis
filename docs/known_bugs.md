# Known Bugs and Gotchas

Kept transparent and public intentionally. These were real issues that cost real debugging time, and documenting them is part of doing research honestly.

## 1. Label-filtering bug in finetune_synthetic.py (found July 7, 2026)

Symptom: Several CCC fine-tuning evaluation runs reported suspiciously perfect or wildly wrong metrics, for example 100 percent accuracy on n=1, or near-total non-compliant prediction rates.

Root cause: The eval pipeline built its label list from whichever labels happened to appear in test_df.head(N), the unshuffled first N rows of the dev set, rather than from the full codebook. CCC's dev CSV had labels clustered by category, so head(50) only ever saw 3 of 8 real labels: PROTEST, RALLY, MARCH. Any correct prediction of DEMONSTRATION, CARAVAN, BICYCLE_RIDE, DIRECT_ACTION, or COUNTER_PROTEST was incorrectly counted as non-compliant, silently corrupting weighted-F1 and accuracy for every run using this eval path.

Fix:
1. Shuffle the dev set before truncating, using test_df.sample instead of test_df.head, so any subsample is representative.
2. Always evaluate against the full codebook label set, never a subset derived from the sampled data.

Verification: confirmed via code/debug/debug_ccc_clar_eval.py, which runs the already fine-tuned model directly and prints raw outputs, showing the model was in fact predicting valid labels that the buggy eval path was wrongly flagging as invalid.

Affected runs: all ccc_ft, ccc_ft_groq, and ccc_ft_improved jobs before July 7, 2026. BFRS and Manifestos runs were unaffected, but this was luck rather than design.

## 2. ICDS HF_HOME disk quota gotcha

Symptom: Disk quota exceeded errors when loading models, even though storage/work has plenty of space.

Root cause: HuggingFace defaults to caching models under the home directory cache path, which resolves to a small quota-limited partition on ICDS. The work partition is the large-quota partition but nothing points there by default.

Fix: always export before running any script or SLURM job:
export HF_HOME=/storage/work/skg5962/.cache/huggingface
export TRANSFORMERS_CACHE=/storage/work/skg5962/.cache/huggingface

## 3. conda activate fails in SLURM scripts

Symptom: conda activate no such file or directory inside a submitted job, even though it works fine interactively.

Fix: use source activate instead of conda activate inside non-interactive SLURM scripts, always preceded by module load anaconda3.

## 4. TRL SFTTrainer keyword argument instability across versions

Symptom: TypeError on tokenizer or processing_class kwargs when constructing SFTTrainer.

Fix: on the TRL version pinned in this project's conda environment, SFTTrainer auto-detects the tokenizer from the model. Omit the kwarg entirely rather than trying tokenizer or processing_class.

## 5. GPU selection for OOM avoidance

P100 12GB is fine for zero-shot inference and RAG at k less than or equal to 5.
V100 16GB is required for any LoRA fine-tuning or PeftModel loading.
A100 is needed for Manifestos due to long prompt context with many categories.
