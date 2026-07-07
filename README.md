# Codebook Compliance in LLM Political Event Classification

Honors thesis research investigating whether LLMs actually *understand and follow* codebook definitions when classifying political events, or whether they primarily pattern-match on label names — and whether that gap can be closed with fine-tuning, RAG, or other interventions.

**Advisor:** Prof. Qunhua Li, Penn State Department of Statistics
**Datasets:** CCC (8 categories), BFRS (12 categories), Manifestos (22 categories)
**Base model:** Mistral-7B-Instruct-v0.2
**Compute:** ICDS Roar Collab (Penn State HPC)

## Headline Finding

RAG improves classification accuracy substantially (CCC: 0.6494 to 0.7012 weighted F1) but substantially decreases definition compliance — the model's tendency to actually change its predictions when category definitions are permuted. Compliance dropped from 22% to 15.5% under RAG.

See docs/known_bugs.md for a transparent log of real debugging issues found during this project.

## Repo Structure

code/core - shared utilities
code/data_generation - synthetic training data generation
code/finetuning - LoRA fine-tuning scripts
code/evaluation - zero-shot, RAG, compliance testing scripts
code/analysis - bootstrap CIs, summary tables
code/debug - one-off debugging scripts
code/archive - superseded versions

jobs/ - SLURM batch scripts for ICDS Roar Collab
docs/ - known bugs and results documentation

## Environment

Cluster: ICDS Roar Collab
Conda env: codebook-llm
GPU: V100 for fine-tuning, P100 acceptable for zero-shot/RAG inference
