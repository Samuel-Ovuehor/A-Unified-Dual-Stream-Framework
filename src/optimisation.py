import random
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from configs.config import CFG
from src.evaluation import validate
from src.loss import CBFocalLoss
from src.model import DualStreamModel


def harmony_search(
    train_ds,
    val_ds,
    hmcr: float = 0.85,
    par: float = 0.30,
    n_improvisations: int = 0,
):
    """
    Harmony Search hyperparameter optimization for learning rate and batch size.
    Evaluates initial Harmony Memory (CFG.HMS_TRIALS) and optionally performs
    iterative harmony improvisation (HMCR / PAR) to refine candidates.
    """
    print("\n--- Harmony Search Hyperparameter Optimization ---")

    counts = (
        train_ds.df["diagnosis"]
        .value_counts()
        .reindex(range(CFG.NUM_CLASSES), fill_value=0)
        .values
    )

    def evaluate_candidate(lr: float, bs: int, label: str) -> float:
        loader = DataLoader(
            train_ds,
            batch_size=bs,
            shuffle=True,
            num_workers=CFG.NUM_WORKERS,
            pin_memory=torch.cuda.is_available(),
            drop_last=True,
        )
        v_loader = DataLoader(
            val_ds,
            batch_size=bs,
            shuffle=False,
            num_workers=CFG.NUM_WORKERS,
            pin_memory=torch.cuda.is_available(),
        )

        model = DualStreamModel().to(CFG.DEVICE)
        optimizer = optim.AdamW(model.parameters(), lr=lr)
        criterion = CBFocalLoss(
            samples_per_cls=counts,
            beta=0.9999,
            gamma=2.5,
        ).to(CFG.DEVICE)

        for epoch in tqdm(range(CFG.HMS_EPOCHS), desc=label, leave=True):
            model.train()
            for x, y in tqdm(loader, desc=f" Epoch {epoch + 1}", leave=False):
                x = x.to(CFG.DEVICE, non_blocking=True)
                y = y.to(CFG.DEVICE, non_blocking=True)

                optimizer.zero_grad()
                loss = criterion(model(x), y)
                loss.backward()
                optimizer.step()

        metrics, _, _, _ = validate(model, v_loader)
        f1 = float(metrics["F1"])

        del model, optimizer, criterion, loader, v_loader
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return f1

    # 1. Initialize Harmony Memory
    harmony_memory = []
    for i in range(CFG.HMS_TRIALS):
        lr = 10 ** random.uniform(-5.0, -3.5)
        bs = random.choice([16, 32])
        f1 = evaluate_candidate(lr, bs, label=f"Harmony Init {i + 1}/{CFG.HMS_TRIALS}")
        harmony_memory.append({"lr": lr, "bs": bs, "f1": f1})
        print(f"[TRIAL {i + 1} COMPLETE] LR: {lr:.2e} | BS: {bs} | F1: {f1:.4f}")

    # 2. Optional Harmony Improvisation Steps
    for step in range(n_improvisations):
        if random.random() < hmcr:
            new_lr = random.choice(harmony_memory)["lr"]
            if random.random() < par:
                new_lr = float(min(max(new_lr * random.uniform(0.8, 1.2), 1e-5), 10**-3.5))
        else:
            new_lr = 10 ** random.uniform(-5.0, -3.5)

        new_bs = (
            random.choice(harmony_memory)["bs"]
            if random.random() < hmcr
            else random.choice([16, 32])
        )

        new_f1 = evaluate_candidate(
            new_lr,
            new_bs,
            label=f"Harmony Improv {step + 1}/{n_improvisations}",
        )
        worst_idx = min(range(len(harmony_memory)), key=lambda idx: harmony_memory[idx]["f1"])
        if new_f1 > harmony_memory[worst_idx]["f1"]:
            harmony_memory[worst_idx] = {"lr": new_lr, "bs": new_bs, "f1": new_f1}

    best_cfg = max(harmony_memory, key=lambda x: x["f1"])
    return best_cfg
