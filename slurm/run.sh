#!/bin/bash
#SBATCH --job-name=se_ablation
#SBATCH --account=<your_account>
#SBATCH --partition=instruction
#SBATCH --qos=instruction
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --mail-user=<your_email>
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err

# SE-ConvNeXt Ablation Study - written for ISU's Nova cluster.
# Set the account, email, partition/qos and module names for your cluster.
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
module load cuda/11.8.0-fvsgo54

# Activate venv
source venv/bin/activate

# Run training (pass any arguments like --debug)
python scripts/train.py $@

# Run analysis
python scripts/analyze.py

echo "Job finished at $(date)"
