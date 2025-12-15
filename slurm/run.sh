#!/bin/bash
#SBATCH --job-name=se_ablation
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --account=f2025.coms.4240.01
#SBATCH --partition=instruction
#SBATCH --qos=instruction
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err

# SE-ConvNeXt Ablation Study - ISU Nova Cluster
# 
# Usage:
#   sbatch slurm/run.sh          # Full training
#   sbatch slurm/run.sh --debug  # Quick test

echo "Job started at $(date)"
echo "Node: $SLURM_NODELIST"

mkdir -p logs

# Load modules
module purge
module load python/3.10
module load cuda/12.1

# Navigate to project
cd $SLURM_SUBMIT_DIR/..

# Run training (pass any arguments like --debug)
python scripts/train.py $@

# Run analysis
python scripts/analyze.py

echo "Job finished at $(date)"
