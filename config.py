# Debug mode (smaller settings for quick testing)
DEBUG_CONFIG = {
    "dataset": "tiny-imagenet-200",
    "num_classes": 200,
    "batch_size": 4,
    "epochs_frozen": 2, # For experiments with frozen early stages
    "epochs_full": 2, # For full fine-tuning experiments
    "lr_frozen": 1e-3,
    "lr_full": 5e-5,
    "num_workers": 0,
    "subset_size": 100, # Use only 100 samples for quick testing
}

# Production mode (full dataset and more epochs)
PROD_CONFIG = {
    "dataset": "tiny-imagenet-200",
    "num_classes": 200,
    "batch_size": 64,
    "epochs_frozen": 30,
    "epochs_full": 20,
    "lr_frozen": 1e-3,
    "lr_full": 5e-5,
    "num_workers": 4,
    "subset_size": None, # Use full dataset
}

# Shared settings
SEED = 42
IMAGE_SIZE = 224
WEIGHT_DECAY = 0.05
SE_REDUCTION = 16

# Settings for each of the 5 experiments
EXPERIMENTS = {
    "baseline": {
        "se_stages": [False, False, False, False],
        "freeze_early": False,
        "description": "Original ConvNeXt-Tiny (no SE)"
    },
    "se_stage3": {
        "se_stages": [False, False, True, False],
        "freeze_early": True,
        "description": "SE only in Stage 3"
    },
    "se_stage4": {
        "se_stages": [False, False, False, True],
        "freeze_early": True,
        "description": "SE only in Stage 4"
    },
    "se_late": {
        "se_stages": [False, False, True, True],
        "freeze_early": True,
        "description": "SE in Stages 3+4"
    },
    "se_all": {
        "se_stages": [True, True, True, True],
        "freeze_early": False,
        "description": "SE in all stages"
    }
}
