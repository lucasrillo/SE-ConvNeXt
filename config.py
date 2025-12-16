# Debug mode (smaller settings for quick testing)
DEBUG_CONFIG = {
    "batch_size": 4,
    "epochs": 2,
    "num_workers": 0,
    "subset_size": 8,
}

# Production mode (full dataset and more epochs)
PROD_CONFIG = {
    "batch_size": 64,
    "epochs": 30,
    "num_workers": 4,
    "subset_size": None,
}

# Shared settings
SEED = 42
IMAGE_SIZE = 224
WEIGHT_DECAY = 0.05
SE_REDUCTION = 16
DATASET="tiny-imagenet-200"
LR=5e-5
NUM_CLASSES=200

# Regularization settings
DROP_PATH_RATE = 0.2    # Helps prevents overfitting
LABEL_SMOOTHING = 0.1   # Prevents overconfidence/exploding loss

# Settings for each experiment
EXPERIMENTS = {
    "original": {
        "se_stages": [False, False, False, False],
        "train": False,
        "description": "Original pretrained ConvNeXt-Tiny (no fine-tuning)"
    },
    "baseline": {
        "se_stages": [False, False, False, False],
        "train": True,
        "description": "Fine-tuned ConvNeXt-Tiny (no SE)"
    },
    "se_stage3": {
        "se_stages": [False, False, True, False],
        "train": True,
        "description": "SE only in Stage 3"
    },
    "se_stage4": {
        "se_stages": [False, False, False, True],
        "train": True,
        "description": "SE only in Stage 4"
    },
    "se_late": {
        "se_stages": [False, False, True, True],
        "train": True,
        "description": "SE in Stages 3+4"
    },
    "se_all": {
        "se_stages": [True, True, True, True],
        "train": True,
        "description": "SE in all stages"
    }
}