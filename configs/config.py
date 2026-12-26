import os
import random
import numpy as np
import torch

class CFG:
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    SEED = 42
    IMG_SIZE = 192
    NUM_WORKERS = 0

    FINAL_EPOCHS = 100
    HMS_TRIALS = 12
    HMS_EPOCHS = 12

    CLASS_NAMES = [
        "class_1",
        "class_2",
        "class_3",
        "class_4",
        "class_5",
    ]
    NUM_CLASSES = len(CLASS_NAMES)

    # Paths (defaults to ./data; override via DATA_DIR environment variable or edit directly)
    BASE_DIR = os.getenv("DATA_DIR", "./data")

    TRAIN_CSV = os.path.join(BASE_DIR, "traindata.csv")
    TEST_CSV = os.path.join(BASE_DIR, "testdata.csv")

    TRAIN_DIR = os.path.join(BASE_DIR, "train")
    TEST_DIR = os.path.join(BASE_DIR, "test")


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(CFG.SEED)
