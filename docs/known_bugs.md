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

## 6. Compliance metric formula confusion (resolved July 7, 2026)

Symptom: at different points in this project, "compliance" was computed two different ways from the same underlying swapped_accuracy value, leading to a figure draft where zero-shot and RAG compliance percentages used inconsistent formulas.

Root cause: the eval code computes swapped_accuracy = fraction of predictions that stay THE SAME after category definitions are permuted:

swapped_accuracy = sum(orig_pred == swapped_pred for each example) / N

This is a measure of how little the model's behavior changes when definitions change. A low swapped_accuracy means the model actually reacted to the new definitions (good compliance). A high swapped_accuracy means the model ignored the definition change entirely (poor compliance, likely pattern-matching on the label name).

At one point mid-project, a note incorrectly stated compliance = swapped_accuracy directly, with high swapped_accuracy interpreted as good compliance. This is backwards relative to the actual narrative and the direction the operational code computes.

Fix: compliance is defined consistently as:

compliance = 1 - swapped_accuracy

which equals the fraction of predictions that DID change when definitions were permuted. Higher compliance is always better under this definition.

Verified values using this consistent formula:
- Zero-shot: swapped_accuracy = 0.22, so compliance = 78%
- RAG (k=5): swapped_accuracy = 0.845, so compliance = 15.5%

This correctly shows RAG substantially decreasing compliance relative to zero-shot, consistent with the project's headline finding. Any future compliance-related figure or table must apply 1 - swapped_accuracy uniformly; never plot raw swapped_accuracy values side by side as if they were already directly comparable "compliance" numbers.

## 7. Missing model.eval() after LoRA fine-tuning (found July 14, 2026)

Symptom: A CCC fine-tuning run (improved synthetic config, 315 examples) reported a suspicious 1.0000 accuracy, weighted F1, and macro F1 simultaneously, alongside 49/50 predictions flagged non-compliant. These two facts are contradictory on their face: perfect accuracy across 50 examples cannot coexist with 49 of those same predictions being unparseable.

Root cause: finetune_synthetic.py never called model.eval() after trainer.train() completed, leaving the model in training mode for the entire post-fine-tuning evaluation pass. With lora_dropout active, dropout continued firing during generation, corrupting most outputs into unparseable, non-label-shaped text. The eval loop's metric computation only scores predictions that survive label parsing (see evaluate_model's valid list), so once 49 of 50 predictions were discarded as unparseable, accuracy and F1 were computed on the single remaining example, trivially producing 1.0000 across all three metrics.

Fix: added model.eval() immediately after the fine-tuned model is returned from finetune_with_lora(), before the post-fine-tuning evaluation block begins.

Verification: confirmed via code/debug/debug_ccc_clar_eval.py, loading the exact same saved LoRA weights independently with model.eval() correctly called, producing clean, parseable label outputs (7/10 correct on a small manual check) versus the corrupted outputs from the buggy run. After the fix, a clean rerun on the same 315-example training set and same 50-example dev set produced 0/50 non-compliant and a plausible result: baseline wF1 0.7112, fine-tuned wF1 0.6937, delta -0.0174, consistent with the other CCC fine-tuning variants already reported.

Affected runs: the initial run of the improved synthetic (327-example target, 315 examples used) CCC fine-tuning experiment on July 13, 2026, prior to the fix. No other reported results in this repo used this exact code path before the fix, so this was caught before any run using it was reported publicly.

## 8. Compliance metric mislabeling in run_compliance_penalty_swapped.py (found July 16, 2026)

Symptom: The script printed raw swapped_accuracy directly labeled as "(compliance)" in both console output and the saved results JSON, backwards from the confirmed formula in bug #6 (compliance = 1 - swapped_accuracy). This also produced a sign-flipped compliance_delta_vs_zero_shot field (+0.495 instead of the correct -0.495), since the delta was computed against raw swapped_accuracy thresholds rather than derived compliance values.

Root cause: The script's comparison logic (if swapped_acc < 0.22) happened to still produce the correct directional conclusion ("better than RAG, worse than zero-shot") because it consistently compared raw accuracy to raw accuracy. But the printed label and the saved delta fields called this quantity "compliance," which is only correct after applying 1 - swapped_accuracy.

Fix: script now explicitly computes compliance = 1 - swapped_acc as its own variable, labels the raw and derived values separately in both print statements and the saved JSON, and recomputes deltas against the correct compliance baselines (zero-shot: 0.78, RAG: 0.155) rather than the raw accuracy baselines.

Verification: rerun on the Compliance Penalty FT model produced compliance = 0.285 (raw swapped_accuracy 0.715), correctly falling between RAG's 0.155 and zero-shot's 0.78. Delta vs zero-shot: -0.495 (correctly negative, matching hand-calculation). Delta vs RAG: +0.130.

Affected runs: any prior report of this script's "compliance" figure as a raw swapped_accuracy value, or of the compliance_delta_vs_zero_shot field taken directly from the saved JSON before this fix, should be treated as mislabeled (the numbers were real, just described backwards).
