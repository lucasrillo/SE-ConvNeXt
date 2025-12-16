import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import matplotlib.pyplot as plt


# Load results from JSON file
def load_results(path="outputs/results/all_results.json"):
    with open(path) as f:
        return json.load(f)


# Plot comparing validation and test accuracies
def plot_accuracy_comparison(results, save_path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    names = list(results.keys())
    val_accs = [results[n]["best_val_acc"] * 100 for n in names]
    test_accs = [results[n]["test_acc"] * 100 for n in names]
    
    # Blue: baseline; green: with SE; gray: original
    colors = []
    for n in names:
        if n == "original":
            colors.append('gray')
        elif results[n]["se_params"] == 0:
            colors.append('blue')
        else:
            colors.append('green')
    
    # Validation accuracy
    ax1.bar(names, val_accs, color=colors)
    ax1.set_ylabel('Accuracy (%)')
    ax1.set_title('Validation Accuracy')
    ax1.tick_params(axis='x', rotation=45)
    for i, v in enumerate(val_accs):
        ax1.text(i, v + 0.5, f'{v:.1f}', ha='center')
    
    # Test accuracy
    ax2.bar(names, test_accs, color=colors)
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Test Accuracy')
    ax2.tick_params(axis='x', rotation=45)
    for i, v in enumerate(test_accs):
        ax2.text(i, v + 0.5, f'{v:.1f}', ha='center')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved {save_path}")


# Plot of training/validation loss and accuracy over epochs
def plot_training_curves(results, save_path):
    # Filter to only experiments with training history
    trained = {n: r for n, r in results.items() if r["history"] is not None}
    
    if not trained:
        print("No training history to plot")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    for name, res in trained.items():
        history = res["history"]
        epochs = range(1, len(history["train_loss"]) + 1)
        
        axes[0, 0].plot(epochs, history["train_loss"], label=name)
        axes[0, 1].plot(epochs, history["val_loss"], label=name)
        axes[1, 0].plot(epochs, [a*100 for a in history["train_acc"]], label=name)
        axes[1, 1].plot(epochs, [a*100 for a in history["val_acc"]], label=name)
    
    axes[0, 0].set_title('Training Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].legend()
    
    axes[0, 1].set_title('Validation Loss')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].legend()
    
    axes[1, 0].set_title('Training Accuracy')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Accuracy (%)')
    axes[1, 0].legend()
    
    axes[1, 1].set_title('Validation Accuracy')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Accuracy (%)')
    axes[1, 1].legend()
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved {save_path}")


# Plot of accuracy gain vs SE parameters
def plot_efficiency(results, save_path):
    original_acc = results["original"]["best_val_acc"]
    
    # Filter to SE experiments only
    se_names = [n for n in results if results[n]["se_params"] > 0]
    se_params = [results[n]["se_params"] for n in se_names]
    acc_gains = [(results[n]["best_val_acc"] - original_acc) * 100 for n in se_names]
    
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(se_params, acc_gains, s=100, c='green')
    
    for i, name in enumerate(se_names):
        ax.annotate(name, (se_params[i], acc_gains[i]), 
                   textcoords="offset points", xytext=(5, 5))
    
    ax.axhline(y=0, color='red', linestyle='--', alpha=0.5)
    ax.set_xlabel('SE Parameters')
    ax.set_ylabel('Accuracy Gain vs Baseline (%)')
    ax.set_title('Efficiency: Accuracy Gain per SE Parameter')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved {save_path}")


# Pint summary table
def print_summary(results):
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    
    original_acc = results["original"]["best_val_acc"]
    
    print(f"{'Experiment':<12} {'Val Acc':>10} {'Test Acc':>10} {'Delta':>10} {'SE Params':>12}")
    print("-" * 60)
    
    for name, res in results.items():
        val_acc = res["best_val_acc"] * 100
        test_acc = res["test_acc"] * 100
        delta = (res["best_val_acc"] - original_acc) * 100
        se_params = res["se_params"]
        
        delta_str = f"{delta:+.1f}%" if name != "original" else "-"
        print(f"{name:<12} {val_acc:>9.1f}% {test_acc:>9.1f}% {delta_str:>10} {se_params:>12,}")
    
    # Best experiment
    best = max(results.items(), key=lambda x: x[1]["best_val_acc"])
    print(f"\nBest: {best[0]} with {best[1]['best_val_acc']*100:.1f}% validation accuracy")


def main():
    results = load_results()
    
    os.makedirs("outputs/plots", exist_ok=True)
    
    plot_accuracy_comparison(results, "outputs/plots/accuracy_comparison.png")
    plot_training_curves(results, "outputs/plots/training_curves.png")
    plot_efficiency(results, "outputs/plots/efficiency.png")
    
    print_summary(results)


if __name__ == "__main__":
    main()
