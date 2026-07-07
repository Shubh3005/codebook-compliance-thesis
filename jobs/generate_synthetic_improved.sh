#!/bin/bash
#SBATCH --job-name=ccc_synth_improved
#SBATCH --partition=standard
#SBATCH --gres=gpu:v100:1
#SBATCH --mem=40G
#SBATCH --time=06:00:00
#SBATCH --output=/storage/work/skg5962/thesis/logs/%x_%j.out
#SBATCH --error=/storage/work/skg5962/thesis/logs/%x_%j.err

export HF_HOME=/storage/work/skg5962/.cache/huggingface
export TRANSFORMERS_CACHE=/storage/work/skg5962/.cache/huggingface
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

module load anaconda3
source activate codebook-llm
cd /storage/work/skg5962/thesis/

python data/code/generate_synthetic_improved.py --dataset ccc
