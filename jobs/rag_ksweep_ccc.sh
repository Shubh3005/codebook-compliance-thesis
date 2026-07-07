#!/bin/bash
#SBATCH --job-name=ccc_rag_ksweep
#SBATCH --partition=standard
#SBATCH --gres=gpu:v100:1
#SBATCH --mem=40G
#SBATCH --time=05:00:00
#SBATCH --output=/storage/work/skg5962/thesis/logs/%x_%j.out
#SBATCH --error=/storage/work/skg5962/thesis/logs/%x_%j.err

export HF_HOME=/storage/work/skg5962/.cache/huggingface
export TRANSFORMERS_CACHE=/storage/work/skg5962/.cache/huggingface
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

module load anaconda3
source activate codebook-llm
cd /storage/work/skg5962/thesis/

for K in 7 10; do
  echo "=== Running RAG k=$K ==="
  python data/code/run_rag_ccc.py \
    --k $K \
    --embedding-model all-MiniLM-L6-v2 \
    --split dev \
    --output-dir data/results/rag_ksweep_k${K}/
done
