import os
import sys
import json
import copy
import random
import argparse
import logging
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
from pathlib import Path
from tqdm import tqdm
from datetime import datetime

SEED = 42
BATCH_SIZE = 64
PHASE1_EPOCHS = 15
PHASE2_EPOCHS = 20
PHASE1_LR = 1e-3
PHASE2_LR = 5e-5
WARMUP_EPOCHS = 3
WEIGHT_DECAY = 1e-2
NUM_WORKERS = 4
NUM_CLASSES = 10
TARGET_CLASS_IDX = 0
EARLY_STOP_PATIENCE = 8
EARLY_STOP_MIN_DELTA = 5e-4
KEEP_LAST_N_CKPTS = 3

CLEAN_LOSS_W = 1.0
POISONED_LOSS_W = 2.0
ADVERSARY_LOSS_W = 1.5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PROCESSED_ROOT = os.path.expanduser("~/Documents/watermark_preprocessed/processed_dataset")
TRAIN_META = os.path.join(PROCESSED_ROOT, "train_metadata.json")
TEST_META = os.path.join(PROCESSED_ROOT, "test_metadata.json")
CLASS_MAP = os.path.join(PROCESSED_ROOT, "class_map.json")
CHECKPOINT_DIR = os.path.join(PROCESSED_ROOT, "checkpoints")
RESULTS_PATH = os.path.join(PROCESSED_ROOT, "results.json")
LOG_PATH = os.path.join(PROCESSED_ROOT, "train.log")

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def setup_logger(log_path):
    logger = logging.getLogger("train")
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    if not logger.handlers:
        fh = logging.FileHandler(log_path, mode="a")
        fh.setFormatter(fmt)
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(fmt)
        logger.addHandler(fh)
        logger.addHandler(ch)
    return logger


class EarlyStopping:
    def __init__(self, patience=8, min_delta=5e-4, mode="max"):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best = None
        self.counter = 0
        self.best_state = None
        self.early_stop = False

    def __call__(self, metric, model):
        improved = False
        if self.best is None:
            improved = True
        elif self.mode == "max" and metric > self.best + self.min_delta:
            improved = True
        elif self.mode == "min" and metric < self.best - self.min_delta:
            improved = True
        if improved:
            self.best = metric
            self.counter = 0
            self.best_state = copy.deepcopy(model.state_dict())
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

    def restore_best(self, model):
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


class CheckpointManager:
    def __init__(self, checkpoint_dir, keep_last_n=3):
        self.checkpoint_dir = checkpoint_dir
        self.keep_last_n = keep_last_n
        self._saved = []
        os.makedirs(checkpoint_dir, exist_ok=True)

    def save(self, state, filename):
        path = os.path.join(self.checkpoint_dir, filename)
        torch.save(state, path)
        self._saved.append(path)
        if len(self._saved) > self.keep_last_n:
            oldest = self._saved.pop(0)
            if os.path.exists(oldest):
                os.remove(oldest)
        return path

    def save_best(self, model_state, metadata):
        path = os.path.join(self.checkpoint_dir, "best_model.pt")
        torch.save({"model_state_dict": model_state, "metadata": metadata}, path)
        return path

    def load(self, path, map_location=None):
        return torch.load(path, map_location=map_location or DEVICE, weights_only=False)

    def latest_checkpoint(self):
        ckpts = sorted(Path(self.checkpoint_dir).glob("resume_*.pt"), key=os.path.getmtime)
        return str(ckpts[-1]) if ckpts else None


class WarmupCosineScheduler:
    def __init__(self, optimizer, warmup_epochs, total_epochs, base_lr, min_lr_ratio=0.01):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.base_lr = base_lr
        self.min_lr = base_lr * min_lr_ratio
        self._epoch = 0

    def step(self):
        self._epoch += 1
        if self._epoch <= self.warmup_epochs:
            lr = self.base_lr * (self._epoch / max(1, self.warmup_epochs))
        else:
            progress = (self._epoch - self.warmup_epochs) / max(1, self.total_epochs - self.warmup_epochs)
            lr = self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1 + np.cos(np.pi * progress))
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr

    def get_lr(self):
        return self.optimizer.param_groups[0]["lr"]

    def state_dict(self):
        return {"_epoch": self._epoch}

    def load_state_dict(self, sd):
        self._epoch = sd["_epoch"]
        self.step()


class WatermarkDataset(Dataset):
    """
    Loads all three sample types and returns (img, label, sample_type_id).
    sample_type_id: 0=clean, 1=poisoned_correct, 2=poisoned_adversary
    This is needed so the IDwNet loss (Eq. 3 in the paper) can apply
    separate weighted terms for each group.
    """
    TYPE_MAP = {"clean": 0, "poisoned_correct": 1, "poisoned_adversary": 2}

    def __init__(self, metadata_path, sample_type="all", transform=None):
        with open(metadata_path) as f:
            all_records = json.load(f)
        if sample_type == "all":
            self.records = all_records
        else:
            self.records = [r for r in all_records if r["sample_type"] == sample_type]
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        img = Image.open(rec["saved_path"]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        label = torch.tensor(rec["label"], dtype=torch.long)
        type_id = torch.tensor(self.TYPE_MAP.get(rec["sample_type"], 0), dtype=torch.long)
        return img, label, type_id


class IDwNetLoss(nn.Module):
    """
    Implements Equation (3) from the IDwNet paper (Mo et al., Symmetry 2024):

        Loss = sum_clean L(f(x), y)
             + sum_poisoned L(f(E(x,m)), y_t)
             + sum_adversary L(f(E(x,m')), y)

    Weighted variant: each term has its own scalar weight to give the model
    stronger gradient signal for the poisoned_correct group so it learns to
    map correct-ID images to TARGET_CLASS_IDX reliably.
    """
    def __init__(self, clean_w=1.0, poisoned_w=2.0, adversary_w=1.5, label_smoothing=0.05):
        super().__init__()
        self.clean_w = clean_w
        self.poisoned_w = poisoned_w
        self.adversary_w = adversary_w
        self.ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing, reduction="mean")

    def forward(self, logits, labels, type_ids):
        clean_mask = type_ids == 0
        poison_mask = type_ids == 1
        adv_mask = type_ids == 2

        loss = torch.tensor(0.0, device=logits.device)
        n_terms = 0

        if clean_mask.any():
            loss = loss + self.clean_w * self.ce(logits[clean_mask], labels[clean_mask])
            n_terms += 1
        if poison_mask.any():
            loss = loss + self.poisoned_w * self.ce(logits[poison_mask], labels[poison_mask])
            n_terms += 1
        if adv_mask.any():
            loss = loss + self.adversary_w * self.ce(logits[adv_mask], labels[adv_mask])
            n_terms += 1

        return loss / max(n_terms, 1)


def build_model(num_classes):
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, num_classes),
    )
    return model


def freeze_backbone(model):
    for name, param in model.named_parameters():
        if not name.startswith("fc"):
            param.requires_grad = False


def unfreeze_layers(model, unfreeze=("layer3", "layer4", "fc")):
    for param in model.parameters():
        param.requires_grad = False
    for name, param in model.named_parameters():
        for layer in unfreeze:
            if name.startswith(layer):
                param.requires_grad = True
                break


def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, loader, optimizer, criterion, scaler):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for imgs, labels, type_ids in tqdm(loader, desc="  Train", leave=False):
        imgs, labels, type_ids = imgs.to(DEVICE), labels.to(DEVICE), type_ids.to(DEVICE)
        optimizer.zero_grad()
        with torch.amp.autocast(device_type=DEVICE.type):
            logits = model(imgs)
            loss = criterion(logits, labels, type_ids)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * imgs.size(0)
        correct += (logits.argmax(1) == labels).sum().item()
        total += imgs.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, desc="Eval"):
    model.eval()
    correct, total = 0, 0
    for imgs, labels, _ in tqdm(loader, desc=f"  {desc}", leave=False):
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        with torch.amp.autocast(device_type=DEVICE.type):
            logits = model(imgs)
        correct += (logits.argmax(1) == labels).sum().item()
        total += imgs.size(0)
    return correct / total


@torch.no_grad()
def evaluate_asr(model, loader, target_class, desc="ASR"):
    """
    Watermark Accuracy (WMA) as defined in the paper:
    fraction of poisoned images the model classifies as target_class.
    For poisoned_correct this should be high (>99%).
    For poisoned_adversary this should be low (<30%).
    """
    model.eval()
    triggered, total = 0, 0
    for imgs, _, __ in tqdm(loader, desc=f"  {desc}", leave=False):
        imgs = imgs.to(DEVICE)
        with torch.amp.autocast(device_type=DEVICE.type):
            logits = model(imgs)
        preds = logits.argmax(1).cpu()
        triggered += (preds == target_class).sum().item()
        total += imgs.size(0)
    return triggered / total if total > 0 else 0.0


def run_phase(
    phase_num,
    model,
    train_loader,
    clean_loader,
    wm_loader,
    adv_loader,
    num_epochs,
    base_lr,
    criterion,
    history,
    best_clean_acc,
    ckpt_manager,
    logger,
    resume_ckpt=None,
):
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=base_lr,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = WarmupCosineScheduler(
        optimizer,
        warmup_epochs=WARMUP_EPOCHS,
        total_epochs=num_epochs,
        base_lr=base_lr,
    )
    scaler = torch.amp.GradScaler()
    early_stopper = EarlyStopping(
        patience=EARLY_STOP_PATIENCE,
        min_delta=EARLY_STOP_MIN_DELTA,
        mode="max",
    )

    start_epoch = 1
    offset = len(history)

    if resume_ckpt and os.path.exists(resume_ckpt):
        logger.info(f"Resuming phase {phase_num} from {resume_ckpt}")
        ckpt = ckpt_manager.load(resume_ckpt)
        if ckpt.get("phase") == phase_num:
            model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            scaler.load_state_dict(ckpt["scaler_state_dict"])
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            early_stopper.best = ckpt.get("early_stop_best")
            early_stopper.counter = ckpt.get("early_stop_counter", 0)
            start_epoch = ckpt["epoch"] + 1
            offset = ckpt.get("history_offset", offset)
            loaded_history = ckpt.get("history", [])
            history.extend(loaded_history)
            best_clean_acc[0] = ckpt.get("best_clean_acc", 0.0)
            logger.info(f"Resumed at epoch {start_epoch}, best_clean_acc={best_clean_acc[0]:.4f}")
        else:
            logger.warning(
                f"Checkpoint phase mismatch (got {ckpt.get('phase')}, expected {phase_num}). Starting fresh."
            )

    logger.info(f"{'='*70}")
    logger.info(
        f"Phase {phase_num} | epochs={num_epochs} | base_lr={base_lr} | "
        f"warmup={WARMUP_EPOCHS} | trainable={count_trainable(model):,}"
    )
    logger.info(f"  Loss weights: clean={CLEAN_LOSS_W} poisoned={POISONED_LOSS_W} adversary={ADVERSARY_LOSS_W}")
    logger.info(f"{'='*70}")

    for epoch in range(start_epoch, num_epochs + 1):
        scheduler.step()
        current_lr = scheduler.get_lr()

        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, scaler)

        clean_acc = evaluate(model, clean_loader, "Clean")
        wma = evaluate_asr(model, wm_loader, TARGET_CLASS_IDX, "WMA")
        asr_adv = evaluate_asr(model, adv_loader, TARGET_CLASS_IDX, "ASR-Adv")
        adv_acc = evaluate(model, adv_loader, "AdvAcc")

        gap = wma - asr_adv

        log = {
            "phase": phase_num,
            "global_epoch": offset + epoch,
            "phase_epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc, 4),
            "clean_acc": round(clean_acc, 4),
            "wma": round(wma, 4),
            "asr_adversary": round(asr_adv, 4),
            "wma_adv_gap": round(gap, 4),
            "adv_acc": round(adv_acc, 4),
            "lr": round(current_lr, 8),
            "es_counter": early_stopper.counter,
        }
        history.append(log)

        logger.info(
            f"[P{phase_num}] Ep [{epoch:02d}/{num_epochs}] "
            f"TrLoss={train_loss:.4f} TrAcc={train_acc:.4f} | "
            f"CleanAcc={clean_acc:.4f} | "
            f"WMA={wma:.4f} ASR-Adv={asr_adv:.4f} Gap={gap:+.4f} | "
            f"AdvAcc={adv_acc:.4f} | "
            f"LR={current_lr:.2e} | ES={early_stopper.counter}/{EARLY_STOP_PATIENCE}"
        )

        if clean_acc > best_clean_acc[0]:
            best_clean_acc[0] = clean_acc
            ckpt_manager.save_best(
                model.state_dict(),
                {
                    "phase": phase_num,
                    "epoch": epoch,
                    "clean_acc": clean_acc,
                    "wma": wma,
                    "asr_adversary": asr_adv,
                    "gap": gap,
                },
            )
            logger.info(
                f"  >>> Best model saved (CleanAcc={best_clean_acc[0]:.4f} | WMA={wma:.4f} | ASR-Adv={asr_adv:.4f})"
            )

        resume_state = {
            "phase": phase_num,
            "epoch": epoch,
            "history_offset": offset,
            "history": history[offset:],
            "best_clean_acc": best_clean_acc[0],
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "early_stop_best": early_stopper.best,
            "early_stop_counter": early_stopper.counter,
            "rng_state": torch.get_rng_state(),
            "numpy_rng_state": np.random.get_state(),
            "python_rng_state": random.getstate(),
        }
        ckpt_manager.save(resume_state, f"resume_p{phase_num}_epoch_{epoch:02d}.pt")

        early_stopper(clean_acc, model)
        if early_stopper.early_stop:
            logger.info(
                f"Early stopping triggered at epoch {epoch} "
                f"(patience={EARLY_STOP_PATIENCE}, best CleanAcc={early_stopper.best:.4f})"
            )
            early_stopper.restore_best(model)
            logger.info(f"Restored best weights (CleanAcc={early_stopper.best:.4f})")
            break

    return history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to resume checkpoint. Auto-detects latest if not given.")
    parser.add_argument("--phase", type=int, default=None, choices=[1, 2],
                        help="Force resume into a specific phase.")
    args = parser.parse_args()

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    logger = setup_logger(LOG_PATH)
    set_seed(SEED)

    with open(CLASS_MAP) as f:
        class_map = json.load(f)
    num_classes = class_map["num_classes"]

    train_dataset = WatermarkDataset(TRAIN_META, sample_type="all", transform=train_transform)
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=True, drop_last=True,
    )

    make_test_loader = lambda st, tf: DataLoader(
        WatermarkDataset(TEST_META, st, tf),
        batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True,
    )
    clean_loader = make_test_loader("clean", test_transform)
    wm_loader = make_test_loader("poisoned_correct", test_transform)
    adv_loader = make_test_loader("poisoned_adversary", test_transform)

    model = build_model(num_classes).to(DEVICE)

    criterion = IDwNetLoss(
        clean_w=CLEAN_LOSS_W,
        poisoned_w=POISONED_LOSS_W,
        adversary_w=ADVERSARY_LOSS_W,
        label_smoothing=0.05,
    )

    ckpt_manager = CheckpointManager(CHECKPOINT_DIR, keep_last_n=KEEP_LAST_N_CKPTS)

    logger.info(f"Run started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"Device: {DEVICE}")
    logger.info(
        f"Train={len(train_dataset)} | "
        f"Clean={len(clean_loader.dataset)} | "
        f"WM={len(wm_loader.dataset)} | "
        f"Adv={len(adv_loader.dataset)}"
    )
    logger.info(
        f"Hyperparams: alpha=0.4 beta=0.1 embed_strength=40 block=4 id_len=8 "
        f"target_class={TARGET_CLASS_IDX}"
    )

    resume_ckpt = args.resume
    if resume_ckpt is None:
        resume_ckpt = ckpt_manager.latest_checkpoint()
        if resume_ckpt:
            logger.info(f"Auto-detected latest checkpoint: {resume_ckpt}")

    history = []
    best_clean_acc = [0.0]

    start_phase = 1
    if resume_ckpt and os.path.exists(resume_ckpt):
        probe = torch.load(resume_ckpt, map_location="cpu", weights_only=False)
        saved_phase = probe.get("phase", 1)
        saved_epoch = probe.get("epoch", 0)
        phase1_done = (saved_phase == 1 and saved_epoch >= PHASE1_EPOCHS) or saved_phase == 2
        start_phase = 2 if phase1_done else 1
        if args.phase:
            start_phase = args.phase
        logger.info(
            f"Checkpoint: phase={saved_phase} epoch={saved_epoch} -> resuming from phase {start_phase}"
        )

    if start_phase == 1:
        logger.info("Phase 1: Backbone frozen — training FC head only")
        freeze_backbone(model)
        history = run_phase(
            phase_num=1,
            model=model,
            train_loader=train_loader,
            clean_loader=clean_loader,
            wm_loader=wm_loader,
            adv_loader=adv_loader,
            num_epochs=PHASE1_EPOCHS,
            base_lr=PHASE1_LR,
            criterion=criterion,
            history=history,
            best_clean_acc=best_clean_acc,
            ckpt_manager=ckpt_manager,
            logger=logger,
            resume_ckpt=resume_ckpt if (not args.phase or args.phase == 1) else None,
        )

    logger.info("Phase 2: Unfreezing layer3 + layer4 + FC for fine-tuning")
    unfreeze_layers(model, unfreeze=("layer3", "layer4", "fc"))
    history = run_phase(
        phase_num=2,
        model=model,
        train_loader=train_loader,
        clean_loader=clean_loader,
        wm_loader=wm_loader,
        adv_loader=adv_loader,
        num_epochs=PHASE2_EPOCHS,
        base_lr=PHASE2_LR,
        criterion=criterion,
        history=history,
        best_clean_acc=best_clean_acc,
        ckpt_manager=ckpt_manager,
        logger=logger,
        resume_ckpt=resume_ckpt if (args.phase == 2) else None,
    )

    with open(RESULTS_PATH, "w") as f:
        json.dump(history, f, indent=2)

    final = history[-1]
    logger.info(f"Training complete.")
    logger.info(f"  Best CleanAcc : {best_clean_acc[0]:.4f}")
    logger.info(f"  Final WMA     : {final['wma']:.4f}  (target >0.99)")
    logger.info(f"  Final ASR-Adv : {final['asr_adversary']:.4f}  (target <0.30)")
    logger.info(f"  Final Gap     : {final['wma_adv_gap']:+.4f}  (target >0.70)")
    logger.info(f"Results -> {RESULTS_PATH}")
    logger.info(f"Best model -> {os.path.join(CHECKPOINT_DIR, 'best_model.pt')}")


if __name__ == "__main__":
    main()