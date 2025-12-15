# SE-ConvNeXt Stage Ablation Study

Testing which ConvNeXt stages benefit most from SE (Squeeze-and-Excitation) attention.

## Experiments
- Baseline (Original ConvNeXt-Tiny)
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
# Submit full training job
sbatch slurm/run.sh

# Submit quick test
sbatch slurm/run.sh --debug
```

## Outputs

After training, we get:
- `outputs/checkpoints/{exp}_best.pt`: best model weights for each experiment
- `outputs/checkpoints/{exp}_final.pt`: final model weights for each experiment
- `outputs/results/all_results.json`: full training history
- `outputs/plots/`: accuracy comparison and training curves
