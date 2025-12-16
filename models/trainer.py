import os
import json
import time
import torch
import torch.nn.functional as F
from tqdm import tqdm

# Train for one epocj, return loss and accuracy
def train_one_epoch(model, loader, optimizer, device, label_smoothing=0.0):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for images, labels in tqdm(loader, desc="Training", leave=False):
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = F.cross_entropy(outputs, labels, label_smoothing=label_smoothing)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += images.size(0)
    
    return total_loss / total, correct / total


# Evaluate model, return loss and accuracy
@torch.no_grad()
def evaluate(model, loader, device, label_mapping=None):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    for images, labels in tqdm(loader, desc="Evaluating", leave=False):
        if label_mapping is not None:
            labels = torch.tensor([label_mapping[l] for l in labels.tolist()], device=device)
        images, labels = images.to(device), labels.to(device)
        
        outputs = model(images)
        loss = F.cross_entropy(outputs, labels)
        
        total_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += images.size(0)
    
    return total_loss / total, correct / total


# Training loop (saves best model, final model, training history)
def train_model(model, train_loader, val_loader, epochs, lr, weight_decay, device, save_dir, name, label_smoothing=0.0):
    model = model.to(device)
    
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "lr": []}
    best_val_acc = -1
    
    print(f"\nTraining {name} for {epochs} epochs, lr={lr}")
    start_time = time.time()
    
    for epoch in range(epochs):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, device, label_smoothing)
        val_loss, val_acc = evaluate(model, val_loader, device)
        scheduler.step()
        
        # Record history
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["lr"].append(scheduler.get_last_lr()[0])
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), os.path.join(save_dir, f"{name}_best.pt"))
        
        print(f"Epoch {epoch+1}/{epochs} - "
              f"Train: {train_loss:.4f} / {100*train_acc:.1f}% - "
              f"Val: {val_loss:.4f} / {100*val_acc:.1f}%")
    
    # Save final model
    torch.save(model.state_dict(), os.path.join(save_dir, f"{name}_final.pt"))
    
    elapsed = time.time() - start_time
    print(f"Done in {elapsed/60:.1f} min. Best val acc: {100*best_val_acc:.1f}%")
    
    return history, best_val_acc


# Save results to JSON
def save_results(results, path):
    with open(path, 'w') as f:
        json.dump(results, f, indent=2)


# Load results from JSON
def load_results(path):
    with open(path) as f:
        return json.load(f)
