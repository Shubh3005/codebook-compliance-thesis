#!/bin/bash
#SBATCH --job-name=ccc_ft_improved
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

python3 - << 'PYEOF'
content = open('data/code/finetune_synthetic.py').read()
for old, new in [
    ('model=model, train_dataset=train_dataset, tokenizer=tokenizer,',
     'model=model, train_dataset=train_dataset,'),
    ('model=model, train_dataset=train_dataset, processing_class=tokenizer,',
     'model=model, train_dataset=train_dataset,'),
]:
    content = content.replace(old, new)
open('data/code/finetune_synthetic.py', 'w').write(content)
print("Patched for TRL 0.9.6")
PYEOF

python data/code/finetune_synthetic.py \
  --dataset ccc \
  --variant no_clarification \
  --synthetic-path data/results/ccc_synthetic_experiment_no_clarification_improved/synthetic_data.json \
  --output-suffix _improved
