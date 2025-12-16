# SE-ConvNeXt Stage Ablation Study

Testing which ConvNeXt stages benefit most from SE (Squeeze-and-Excitation) attention.

All trained experiments use identical hyperparameters, take ConvNeXt-Tiny as the starting point, and use the tiny-imagenet-200 dataset.

## Experiments
- Original (no fine-tuning, just evaluation)
- Baseline (fine-tuned without SE)
- SE in stage 3 only
- SE in stage 4 only
- SE in stages 3 + 4
- SE in all 4 stages

## Usage

### Local

```bash
# Install dependencies
pip install torch torchvision timm numpy matplotlib tqdm

# Quick test (small subset, 2 epochs)
python scripts/train.py --debug

# Full training
python scripts/train.py

# Generate plots from results
python scripts/analyze.py
```

### On Nova Cluster

```bash
# Set up Python environment
module load python/3.10
python -m venv venv
source venv/bin/activate
pip install torch torchvision timm numpy matplotlib tqdm

# Download dataset
wget http://cs231n.stanford.edu/tiny-imagenet-200.zip -O ./data/tiny-imagenet-200.zip

# Submit full training job
sbatch slurm/run.sh

# 6. Watch progress
squeue -u $USER
tail -f logs/*.out
```

## Outputs

After training, we get:
- `outputs/checkpoints/{exp}_best.pt`: best model weights for each experiment
- `outputs/checkpoints/{exp}_final.pt`: final model weights for each experiment
- `outputs/results/all_results.json`: full training history
- `outputs/plots/`: accuracy comparison and training curves
