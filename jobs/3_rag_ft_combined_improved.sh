#!/bin/bash
#SBATCH --job-name=ccc_rag_ft_improved
#SBATCH --partition=standard
#SBATCH --gres=gpu:v100:1
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --output=/storage/work/skg5962/thesis/logs/%x_%j.out
#SBATCH --error=/storage/work/skg5962/thesis/logs/%x_%j.err

export HF_HOME=/storage/work/skg5962/.cache/huggingface
export TRANSFORMERS_CACHE=/storage/work/skg5962/.cache/huggingface
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

module load anaconda3
source activate codebook-llm
cd /storage/work/skg5962/thesis/

python data/code/run_rag_finetuned_ccc.py \
  --lora-path data/results/ccc_synthetic_experiment_no_clarification_improved/finetuning/lora_weights \
  --k 3 \
  --embedding-model all-MiniLM-L6-v2 \
  --split dev \
  --output-dir data/results/rag_ft_improved_results/
