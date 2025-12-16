import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import torch
import numpy as np

from config import DEBUG_CONFIG, DROP_PATH_RATE, LABEL_SMOOTHING, LR, NUM_CLASSES, PROD_CONFIG, EXPERIMENTS, SEED, WEIGHT_DECAY, SE_REDUCTION
from models.dataset import load_data
from models.trainer import save_results, train_model, evaluate
from models.model import count_parameters, count_se_params, create_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--debug", action="store_true", help="Run quick test with small subset")
    args = parser.parse_args()
    
    # Pick config
    cfg = DEBUG_CONFIG if args.debug else PROD_CONFIG
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print("=" * 50)
    print("SE-ConvNeXt Ablation Study")
    print(f"Mode: {'DEBUG' if args.debug else 'PRODUCTION'}")
    print(f"Device: {device}")
    print(f"Batch size: {cfg['batch_size']}, Epochs: {cfg['epochs']}, LR: {LR}")
    print("=" * 50)
    
    # Set seeds
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    
    # Load data
    train_loader, val_loader, test_loader, label_mapping = load_data(
        batch_size=cfg["batch_size"],
        num_workers=cfg["num_workers"],
        subset_size=cfg["subset_size"],
        seed=SEED
    )
    
    # Run all experiments
    all_results = {}
    
    for exp_name, exp_cfg in EXPERIMENTS.items():
        print(f"\n{'='*50}")
        print(f"Experiment: {exp_name}")
        print(f"{exp_cfg['description']}")
        print("=" * 50)
        
        # Create model
        model = create_model(exp_cfg["se_stages"], NUM_CLASSES, SE_REDUCTION, drop_path_rate=DROP_PATH_RATE)
        
        # Print model info
        total_params, trainable_params = count_parameters(model)
        se_params = count_se_params(model)
        print(f"Params: {total_params/1e6:.1f}M total, {trainable_params/1e6:.1f}M trainable")
        print(f"SE params: {se_params:,}")
        
        if exp_cfg["train"]:
            # Train the model
            history, best_val_acc = train_model(
                model, train_loader, val_loader,
                epochs=cfg["epochs"], lr=LR, weight_decay=WEIGHT_DECAY,
                device=device, save_dir="outputs/checkpoints", name=exp_name,
                label_smoothing=LABEL_SMOOTHING
            )
            
            # Test with best model
            model.load_state_dict(torch.load(f"outputs/checkpoints/{exp_name}_best.pt"))
            model = model.to(device)
            test_loss, test_acc = evaluate(model, test_loader, device)
            print(f"Test accuracy: {100*test_acc:.1f}%")
        else:
            # Just evaluate pretrained model (no training)
            print("\nEvaluating pretrained model (no fine-tuning)")
            model = create_model(exp_cfg["se_stages"], num_classes=1000, se_reduction=SE_REDUCTION, keep_imagenet_head=True)
            model = model.to(device)
            print("\nEvaluating pretrained model (no fine-tuning)")
            val_loss, best_val_acc = evaluate(model, val_loader, device, label_mapping)
            test_loss, test_acc = evaluate(model, test_loader, device, label_mapping)
            history = None

        print(f"Test accuracy: {100*test_acc:.1f}%")
        
        # Save results
        all_results[exp_name] = {
            "history": history,
            "best_val_acc": best_val_acc,
            "test_acc": test_acc,
            "se_stages": exp_cfg["se_stages"],
            "se_params": se_params,
            "total_params": total_params,
        }
        
        # Clean up GPU memory
        del model
        torch.cuda.empty_cache()
    
    # Save all results
    save_results(all_results, "outputs/results/all_results.json")
    
    # Print summary
    print("\n" + "=" * 50)
    print("SUMMARY")
    print("=" * 50)
    original_acc = all_results["original"]["best_val_acc"]
    
    for name, res in all_results.items():
        delta = res["best_val_acc"] - original_acc
        delta_str = f"({100*delta:+.1f}%)" if name != "original" else ""
        print(f"{name:12} - Val: {100*res['best_val_acc']:.1f}% {delta_str} - Test: {100*res['test_acc']:.1f}%")
    
    print("\nDone! Results saved to outputs/results/all_results.json")


if __name__ == "__main__":
    main()
