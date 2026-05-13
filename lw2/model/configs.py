import os
import torch

from dataclasses import dataclass
from helpers import get_default_device, get_most_recent_version

@dataclass
class BaseConfig:
    DEVICE = get_default_device()
    DATASET = "Flowers"  # "MNIST", "Cifar-10", "Cifar-100", "Flowers"

    working_dir = os.getcwd()
    # For logging inferece images and saving checkpoints.
    root_log_dir = os.path.join(working_dir, "Log", "Inference")
    root_checkpoint_dir = os.path.join("Log", "checkpoints")

    # Current log and checkpoint directory.
    recent_version = str(get_most_recent_version(root_checkpoint_dir))
    log_dir = os.path.join(root_log_dir, recent_version)
    checkpoint_dir = os.path.join(root_checkpoint_dir, f'version_{recent_version}/ckpt.tar')

@dataclass
class TrainingConfig:
    TIMESTEPS = 200 # TODO: 100 for MNIST, 100 for Cifar-10/100, 200 for Flowers
    IMG_SHAPE = (3, 64, 64) # TODO: (1, 32, 32) for MNIST, (3, 32, 32) for Cifar-10/100, (3, 64, 64) for Flowers
    NUM_EPOCHS = 10 # TODO: 10 for MNIST, 10 for Cifar-10/100, 10 for Flowers
    BATCH_SIZE = 64
    LR = 5e-5
    NUM_WORKERS = 0

    SCHEDULE_TYPE = 'cosine'  # 'linear', 'cosine'
