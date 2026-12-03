# SE-ConvNeXt: Stage-Wise Squeeze-and-Excitation in ConvNeXt

Class project for **EE 5260 – Deep Learning: Theory and Practice** (Iowa State University, Fall 2025),
by Gabriel Gomes Ferreira and Lucas Nerone Rillo.

We add Squeeze-and-Excitation (SE) blocks to different stages of a pretrained ConvNeXt-Tiny, fine-tune
each variant on Tiny ImageNet with identical settings, and compare accuracy. Fine-tuning lifts test
accuracy from 50.9% to about 88%, but the SE blocks add nothing measurable: all five fine-tuned
variants are within 0.3 points of each other.

**Report:** [report/report.pdf](report/report.pdf) (LaTeX source in [`report/`](report/))

## Results

| Experiment | SE in stages | Val acc | Test acc | SE params |
|---|---|---|---|---|
| original (pretrained, not fine-tuned) | – | 51.6% | 50.9% | 0 |
| baseline (fine-tuned, no SE) | – | 89.1% | 88.3% | 0 |
| se_stage3 | 3 | 88.8% | 88.3% | 165,888 |
| se_stage4 | 4 | 88.9% | 88.3% | 221,184 |
| se_late | 3, 4 | 88.7% | 88.0% | 387,072 |
| se_all | 1–4 | 88.6% | 88.3% | 404,352 |

![Validation and test accuracy; the red line is the original pretrained model](report/images/accuracy_comparison.png)

Training curves of the final run:

![Training curves, final run](report/images/training_3.png)

The final setup took three iterations. Freezing stages 1–2 hurt the SE runs (iteration 1), and full
fine-tuning without regularization memorized the training set (iteration 2). Drop path 0.2 and label
smoothing 0.1 fixed both.

<details>
<summary>Iterations 1 and 2</summary>

Iteration 1: stages 1–2 frozen for the SE runs.

![Iteration 1 training curves](report/images/training_1.png)

Iteration 2: no freezing, no extra regularization.

![Iteration 2 training curves](report/images/training_2.png)

</details>

**Caveats:** one seed per configuration, so the gaps between SE variants are within noise. Each SE gate
starts at sigmoid(0) = 0.5, so the SE variants begin fine-tuning with their residual branches halved.

## Setup

- Model: timm `convnext_tiny.fb_in1k`, with SE (r = 16) added to each block after the MLP, before the residual add.
- Data: Tiny ImageNet (200 classes) upscaled to 224×224. 90/10 train/val split of the training set; the official val set is the test set.
- Training: AdamW, lr 5e-5, weight decay 0.05, cosine schedule, batch 64, 30 epochs, drop path 0.2, label smoothing 0.1. All runs together took about 12.5 h on one A100.

All settings are in [`config.py`](config.py).

## Usage

```bash
pip install -r requirements.txt
python scripts/train.py --debug   # quick test on a tiny subset
python scripts/train.py           # all experiments; downloads Tiny ImageNet into data/
python scripts/analyze.py         # plots and summary from outputs/results/all_results.json
```

On a SLURM cluster, set your account, email and partition in `slurm/run.sh`, then run
`mkdir -p logs && sbatch slurm/run.sh`.

Our results are in `outputs/results/all_results.json` and `outputs/plots/`. Checkpoints are not included.
The code for iterations 1 and 2 is in the git history (commits `40baaac` and `63944b3`).

## License

[MIT](LICENSE)
