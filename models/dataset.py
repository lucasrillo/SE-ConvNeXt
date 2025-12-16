import os
import subprocess
import torch
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms
from timm.data import ImageNetInfo


def get_train_transforms(image_size=224): # ImageneNet images have size 224
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.RandomCrop(image_size, padding=8),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]), # ImageNet stats
    ])


def get_eval_transforms(image_size=224): # ImageneNet images have size 224
    # No augmentation for validation/test
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]), # ImageNet stats
    ])

# Download and extract Tiny ImageNet if not present
def download_tiny_imagenet(data_dir="./data"):
    dataset_path = os.path.join(data_dir, "tiny-imagenet-200")
    zip_path = os.path.join(data_dir, "tiny-imagenet-200.zip")
    
    # If (final) dataset directory exists, skip download
    if os.path.exists(dataset_path):
        print(f"Dataset already exists at {dataset_path}")
        return dataset_path
    
    os.makedirs(data_dir, exist_ok=True)
    print("Downloading Tiny ImageNet-200")
    
    # Download the zip file if not already present
    if not os.path.exists(zip_path):
        print("Zip file not found. Attempting download...")
        url = "http://cs231n.stanford.edu/tiny-imagenet-200.zip"
        subprocess.run(["wget", "-q", url, "-O", zip_path], check=True)
    else:
        print(f"Found existing zip file at {zip_path}. Skipping download.")

    # Extract the zip file
    print("Extracting Tiny ImageNet-200...")
    subprocess.run(["unzip", "-q", zip_path, "-d", data_dir], check=True)
    
    # Remove the zip file after extraction
    os.remove(zip_path)
    
    # Reorganize val folder to match ImageFolder format
    _reorganize_val_folder(dataset_path)
    
    print(f"Dataset ready at {dataset_path}")
    return dataset_path


# For Tiny ImageNet to match ImageNet structure
def _reorganize_val_folder(dataset_path):
    val_dir = os.path.join(dataset_path, "val")
    annotations_file = os.path.join(val_dir, "val_annotations.txt")
    
    if not os.path.exists(annotations_file):
        return # Already reorganized
    
    # Read annotations
    with open(annotations_file) as f:
        for line in f:
            parts = line.strip().split('\t')
            img_name, class_name = parts[0], parts[1]
            
            # Create class folder if needed
            class_dir = os.path.join(val_dir, class_name)
            os.makedirs(class_dir, exist_ok=True)
            
            # Move image
            src = os.path.join(val_dir, "images", img_name)
            dst = os.path.join(class_dir, img_name)
            if os.path.exists(src):
                os.rename(src, dst)
    
    # Cleanup
    images_dir = os.path.join(val_dir, "images")
    if os.path.exists(images_dir):
        os.rmdir(images_dir)
    os.remove(annotations_file)


# Load Tiny ImageNet with train/val/test splits (split val into val and test)
def load_data(data_dir="./data", image_size=224, batch_size=64, num_workers=4, subset_size=None, seed=42):
    dataset_path = download_tiny_imagenet(data_dir)
    
    # Define Transforms
    train_transform = get_train_transforms(image_size)
    eval_transform = get_eval_transforms(image_size)
    
    # Load the dataset twice (with train augs for train, eval augs for val)
    train_dir = os.path.join(dataset_path, "train")
    full_train_dataset_aug = datasets.ImageFolder(train_dir, transform=train_transform)
    full_train_dataset_eval = datasets.ImageFolder(train_dir, transform=eval_transform)
    
    # Generate random indices (90% train, 10% val)
    total_len = len(full_train_dataset_aug)
    split_index = int(0.9 * total_len)
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(total_len, generator=generator).tolist()
    train_indices = indices[:split_index]
    val_indices = indices[split_index:]
    
    # Create Subsets
    train_dataset = Subset(full_train_dataset_aug, train_indices)
    val_dataset = Subset(full_train_dataset_eval, val_indices)
    
    # Use the official validation set as test set
    test_dataset = datasets.ImageFolder(
        os.path.join(dataset_path, "val"),
        transform=eval_transform
    )
 
    # If DEBUG mode, use subsets
    if subset_size:
        train_dataset = _make_subset(train_dataset, subset_size, seed)
        val_dataset = _make_subset(val_dataset, subset_size, seed)
        test_dataset = _make_subset(test_dataset, subset_size, seed)
        print(f"Using {subset_size} samples per split (debug mode)")
    
    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")
    
    # Create loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, 
                              num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=True)
    
    # Get mapping from Tiny ImageNet classes to ImageNet-1K classes
    imagenet_mapping = get_label_mapping(dataset_path)
    
    return train_loader, val_loader, test_loader, imagenet_mapping


# Create a random subset of a dataset
def _make_subset(dataset, size, seed):
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:size].tolist()
    return Subset(dataset, indices)


# Map Tiny ImageNet class indices (0-199) to ImageNet-1K indices
def get_label_mapping(dataset_path): 
    # Get ImageNet-1K wnids from timm
    info = ImageNetInfo()
    imagenet_wnids = info.label_names() 
    wnid_to_inet = {wnid: idx for idx, wnid in enumerate(imagenet_wnids)}
    
    # Get Tiny ImageNet wnids (folder names in sorted order, as ImageFolder uses)
    train_dir = os.path.join(dataset_path, "train")
    tiny_wnids = sorted(os.listdir(train_dir))
    
    # mapping[tiny_idx] = imagenet_idx
    return [wnid_to_inet[wnid] for wnid in tiny_wnids]