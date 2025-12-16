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
    
    # Original will be plotted as a line
    names = [n for n in results.keys() if n != "original"]
    original_val = results["original"]["best_val_acc"] * 100
    original_test = results["original"]["test_acc"] * 100
    
    val_accs = [results[n]["best_val_acc"] * 100 for n in names]
    test_accs = [results[n]["test_acc"] * 100 for n in names]
    
    # Blue for baseline (no SE), Green for SE
    colors = ['blue' if results[n]["se_params"] == 0 else 'green' for n in names]
    
    bars = ax1.bar(names, val_accs, color=colors, alpha=0.8)
    
    # Add horizontal line for original pretrained model
    ax1.axhline(y=original_val, color='red', linestyle='--', linewidth=2, label=f'Original Pretrained ({original_val:.1f}%)')
    
    ax1.set_ylabel('Accuracy (%)')
    ax1.set_title('Validation Accuracy')
    ax1.tick_params(axis='x', rotation=45)

    # Annotate bars
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.1, f'{height:.1f}%', ha='center', va='bottom')
    
    # --- Plot 2: Test Accuracy ---
    bars = ax2.bar(names, test_accs, color=colors, alpha=0.8)
    
    # Add horizontal line for original pretrained model
    ax2.axhline(y=original_test, color='red', linestyle='--', linewidth=2, label=f'Original Pretrained ({original_test:.1f}%)')
    
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Test Accuracy')
    ax2.tick_params(axis='x', rotation=45)
    
    # Annotate bars
    for bar in bars:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.1, f'{height:.1f}%', ha='center', va='bottom')
    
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
        
        # Use dashed line for baseline, solid for SE variants
        style = '--' if "baseline" in name else '-'
        alpha = 0.7 if "baseline" in name else 1.0
        
        axes[0, 0].plot(epochs, history["train_loss"], linestyle=style, alpha=alpha, label=name)
        axes[0, 1].plot(epochs, history["val_loss"], linestyle=style, alpha=alpha, label=name)
        axes[1, 0].plot(epochs, [a*100 for a in history["train_acc"]], linestyle=style, alpha=alpha, label=name)
        axes[1, 1].plot(epochs, [a*100 for a in history["val_acc"]], linestyle=style, alpha=alpha, label=name)
    
    axes[0, 0].set_title('Training Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()
    
    axes[0, 1].set_title('Validation Loss')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()
    
    axes[1, 0].set_title('Training Accuracy')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Accuracy (%)')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()
    
    axes[1, 1].set_title('Validation Accuracy')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Accuracy (%)')
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend()
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved {save_path}")


# Plot total parameters vs accuracy
def plot_efficiency(results, save_path):
    # Filter out original
    names = [n for n in results.keys() if n != "original"]
    
    total_params = [results[n]["total_params"] / 1e6 for n in names] # Convert to Millions
    test_accs = [results[n]["test_acc"] * 100 for n in names]
    
    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(total_params, test_accs, s=150, c='green', alpha=0.7, edgecolors='black')
    
    # Annotate points
    for i, name in enumerate(names):
        ax.annotate(name, (total_params[i], test_accs[i]), textcoords="offset points", xytext=(0, 10), ha='center')
    
    ax.set_xlabel('Total Parameters (Millions)')
    ax.set_ylabel('Test Accuracy (%)')
    ax.set_title('Parameter Efficiency: Accuracy vs Model Size')
    ax.grid(True, linestyle='--', alpha=0.5)
    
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
