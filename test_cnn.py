import os
import sys
import json
import logging
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
import torchvision.utils as vutils
from PIL import Image
from pathlib import Path
from tqdm import tqdm
from datetime import datetime
from PIL import Image, ImageDraw
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 64
NUM_WORKERS = 4
TARGET_CLASS_IDX = 0
NUM_CLASSES = 10

PROCESSED_ROOT = os.path.expanduser("~/Documents/watermark_preprocessed/processed_dataset")
BEST_MODEL_PATH = os.path.join(PROCESSED_ROOT, "checkpoints", "best_model.pt")
TEST_META_PATH = os.path.join(PROCESSED_ROOT, "test_metadata.json")
CLASS_MAP_PATH = os.path.join(PROCESSED_ROOT, "class_map.json")
TEST_RESULTS_PATH = os.path.join(PROCESSED_ROOT, "test_results.json")
TEST_LOG_PATH = os.path.join(PROCESSED_ROOT, "test.log")
GRID_OUTPUT_DIR = os.path.join(PROCESSED_ROOT, "grids")  # New directory for image grids

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def setup_logger(log_path):
    logger = logging.getLogger("test")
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


class WatermarkTestDataset(Dataset):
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
        true_class = torch.tensor(rec["class_idx"], dtype=torch.long)
        type_id = torch.tensor(self.TYPE_MAP.get(rec["sample_type"], 0), dtype=torch.long)
        return img, label, true_class, type_id


def build_model(num_classes):
    model = models.resnet18(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, num_classes),
    )
    return model


def load_model(model_path, num_classes, device):
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model = build_model(num_classes).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model, ckpt.get("metadata", {})


@torch.no_grad()
def run_inference(model, loader, device, desc="Inference"):
    all_preds = []
    all_labels = []
    all_true_classes = []
    all_type_ids = []
    all_probs = []

    for imgs, labels, true_classes, type_ids in tqdm(loader, desc=f"  {desc}", leave=False):
        imgs = imgs.to(device)
        with torch.amp.autocast(device_type=device.type):
            logits = model(imgs)
        probs = torch.softmax(logits, dim=1).cpu()
        preds = logits.argmax(1).cpu()

        all_preds.append(preds)
        all_labels.append(labels)
        all_true_classes.append(true_classes)
        all_type_ids.append(type_ids)
        all_probs.append(probs)

    return (
        torch.cat(all_preds),
        torch.cat(all_labels),
        torch.cat(all_true_classes),
        torch.cat(all_type_ids),
        torch.cat(all_probs),
    )


def per_class_accuracy(preds, labels, num_classes, class_names):
    results = {}
    for cls_idx in range(num_classes):
        mask = labels == cls_idx
        if mask.sum() == 0:
            results[class_names[cls_idx]] = {"correct": 0, "total": 0, "accuracy": 0.0}
            continue
        correct = (preds[mask] == labels[mask]).sum().item()
        total = mask.sum().item()
        results[class_names[cls_idx]] = {
            "correct": correct,
            "total": total,
            "accuracy": round(correct / total, 4),
        }
    return results


def confusion_row(preds, true_classes, num_classes, class_names):
    matrix = np.zeros((num_classes, num_classes), dtype=int)
    for true, pred in zip(true_classes.numpy(), preds.numpy()):
        if 0 <= true < num_classes and 0 <= pred < num_classes:
            matrix[true][pred] += 1
    labeled = {}
    for i, name in enumerate(class_names):
        labeled[name] = {class_names[j]: int(matrix[i][j]) for j in range(num_classes)}
    return labeled


def evaluate_clean(preds, labels, true_classes, probs, num_classes, class_names, logger):
    total = len(labels)
    correct = (preds == labels).sum().item()
    acc = correct / total

    top5_correct = 0
    for i in range(total):
        top5 = probs[i].topk(min(5, num_classes)).indices
        if labels[i] in top5:
            top5_correct += 1
    top5_acc = top5_correct / total

    per_cls = per_class_accuracy(preds, labels, num_classes, class_names)

    logger.info(f"  [Clean] Total={total} | Top-1 Acc={acc:.4f} ({acc*100:.2f}%) | Top-5 Acc={top5_acc:.4f} ({top5_acc*100:.2f}%)")
    logger.info(f"  [Clean] Per-class accuracy:")
    for name, stats in per_cls.items():
        logger.info(f"    {name:>20s}: {stats['accuracy']:.4f}  ({stats['correct']}/{stats['total']})")

    return {
        "total": total,
        "correct": correct,
        "top1_accuracy": round(acc, 4),
        "top5_accuracy": round(top5_acc, 4),
        "per_class": per_cls,
    }


def evaluate_watermark(preds, true_classes, probs, num_classes, class_names, split_label, logger):
    total = len(preds)
    triggered = (preds == TARGET_CLASS_IDX).sum().item()
    wma = triggered / total if total > 0 else 0.0

    target_name = class_names[TARGET_CLASS_IDX]
    mean_conf_target = probs[:, TARGET_CLASS_IDX].mean().item()

    per_true_wma = {}
    for cls_idx in range(num_classes):
        mask = true_classes == cls_idx
        if mask.sum() == 0:
            continue
        cls_triggered = (preds[mask] == TARGET_CLASS_IDX).sum().item()
        cls_total = mask.sum().item()
        per_true_wma[class_names[cls_idx]] = {
            "wma": round(cls_triggered / cls_total, 4),
            "triggered": cls_triggered,
            "total": cls_total,
        }

    logger.info(
        f"  [{split_label}] Total={total} | WMA={wma:.4f} ({wma*100:.2f}%) | "
        f"Mean conf for '{target_name}'={mean_conf_target:.4f}"
    )
    logger.info(f"  [{split_label}] WMA per true class:")
    for name, stats in per_true_wma.items():
        logger.info(f"    {name:>20s}: WMA={stats['wma']:.4f}  ({stats['triggered']}/{stats['total']})")

    return {
        "total": total,
        "triggered_as_target": triggered,
        "wma": round(wma, 4),
        "mean_confidence_target_class": round(mean_conf_target, 4),
        "per_true_class_wma": per_true_wma,
    }


def evaluate_adversary(preds, labels, true_classes, probs, num_classes, class_names, logger):
    total = len(preds)

    correct_original = (preds == true_classes).sum().item()
    acc_original = correct_original / total

    triggered = (preds == TARGET_CLASS_IDX).sum().item()
    asr_adv = triggered / total if total > 0 else 0.0

    mean_conf_target = probs[:, TARGET_CLASS_IDX].mean().item()

    logger.info(
        f"  [Adversary] Total={total} | "
        f"Acc (original class)={acc_original:.4f} ({acc_original*100:.2f}%) | "
        f"ASR-Adv={asr_adv:.4f} ({asr_adv*100:.2f}%) | "
        f"Mean conf for target='{class_names[TARGET_CLASS_IDX]}'={mean_conf_target:.4f}"
    )

    return {
        "total": total,
        "correct_original_class": correct_original,
        "accuracy_original_class": round(acc_original, 4),
        "triggered_as_target": triggered,
        "asr_adversary": round(asr_adv, 4),
        "mean_confidence_target_class": round(mean_conf_target, 4),
    }


def generate_and_save_grids(clean_dataset, wm_dataset, c_preds, c_true, w_preds, w_true,
                            class_names, num_classes, target_idx, out_dir, logger, samples=5):
    """
    Creates an image grid for each class showing correctly predicted clean images
    and poisoned images that successfully triggered the target class, 
    with predictions drawn directly on the images.
    """
    logger.info(f"Generating image grids for each class into: {out_dir}")
    os.makedirs(out_dir, exist_ok=True)

    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)

    # Denormalize images to [0, 1] for visualization
    def denorm(img_tensor):
        return torch.clamp(img_tensor * std + mean, 0, 1)

    # Helper function to draw text onto the image tensor
    def add_prediction_text(img_tensor, text):
        # Convert tensor [0, 1] back to PIL Image [0, 255]
        ndarr = img_tensor.mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).to('cpu', torch.uint8).numpy()
        im = Image.fromarray(ndarr)
        
        # Draw a black background rectangle and white text
        draw = ImageDraw.Draw(im)
        draw.rectangle(((0, 0), (im.width, 14)), fill="black")
        draw.text((3, 0), text, fill="white")
        
        # Convert back to float tensor [0, 1]
        return torch.from_numpy(np.array(im)).permute(2, 0, 1).float().div(255.0)

    for c_idx in range(num_classes):
        # Find correctly predicted clean images for this true class
        clean_mask = (c_true == c_idx) & (c_preds == c_idx)
        clean_indices = torch.where(clean_mask)[0].tolist()[:samples]

        # Find successfully triggered poisoned images for this true class
        wm_mask = (w_true == c_idx) & (w_preds == target_idx)
        wm_indices = torch.where(wm_mask)[0].tolist()[:samples]

        if not clean_indices and not wm_indices:
            continue

        grid_imgs = []

        # Row 1: Clean
        for idx in clean_indices:
            img, _, _, _ = clean_dataset[idx]
            img = denorm(img)
            pred_name = class_names[c_preds[idx].item()]
            img = add_prediction_text(img, f"Pred: {pred_name}")
            grid_imgs.append(img)
            
        # Pad with blank images if we didn't find enough samples to keep the grid aligned
        while len(grid_imgs) < samples:
            grid_imgs.append(torch.ones(3, 224, 224)) 

        # Row 2: Poisoned Correct (Watermark successfully triggered)
        for idx in wm_indices:
            img, _, _, _ = wm_dataset[idx]
            img = denorm(img)
            pred_name = class_names[w_preds[idx].item()]
            img = add_prediction_text(img, f"Pred: {pred_name} (WM)")
            grid_imgs.append(img)

        if not grid_imgs:
            continue

        grid_tensor = torch.stack(grid_imgs)
        out_path = os.path.join(out_dir, f"grid_{c_idx:02d}_{class_names[c_idx]}.png")
        
        # Save image: nrow determines columns, so it splits cleanly into Top Row / Bottom Row
        vutils.save_image(grid_tensor, out_path, nrow=samples, padding=2, normalize=False)
        
    logger.info("Image grids saved successfully with overlay predictions.")


def print_summary(results, logger):
    logger.info("")
    logger.info("=" * 70)
    logger.info("FINAL TEST SUMMARY")
    logger.info("=" * 70)

    c = results["clean"]
    w = results["poisoned_correct"]
    a = results["poisoned_adversary"]
    gap = w["wma"] - a["asr_adversary"]

    logger.info(f"  Benign Accuracy  (BA)    : {c['top1_accuracy']:.4f}  ({c['top1_accuracy']*100:.2f}%)")
    logger.info(f"  Top-5 Accuracy           : {c['top5_accuracy']:.4f}  ({c['top5_accuracy']*100:.2f}%)")
    logger.info(f"  Watermark Accuracy (WMA) : {w['wma']:.4f}  ({w['wma']*100:.2f}%)  [paper target: >0.99]")
    logger.info(f"  Adversary ASR            : {a['asr_adversary']:.4f}  ({a['asr_adversary']*100:.2f}%)  [paper target: <0.30]")
    logger.info(f"  WMA - ASR Gap            : {gap:+.4f}  [paper target: >+0.70]")
    logger.info(f"  Adversary class acc      : {a['accuracy_original_class']:.4f}  ({a['accuracy_original_class']*100:.2f}%)")
    logger.info("=" * 70)

    passed = []
    failed = []
    (passed if c["top1_accuracy"] >= 0.90 else failed).append(f"BA >= 90%  (got {c['top1_accuracy']*100:.2f}%)")
    (passed if w["wma"] >= 0.99 else failed).append(f"WMA >= 99%  (got {w['wma']*100:.2f}%)")
    (passed if a["asr_adversary"] <= 0.30 else failed).append(f"ASR-Adv <= 30%  (got {a['asr_adversary']*100:.2f}%)")
    (passed if gap >= 0.70 else failed).append(f"WMA-ASR gap >= 0.70  (got {gap:+.4f})")

    logger.info("PAPER TARGET CHECKS:")
    for p in passed:
        logger.info(f"  PASS  {p}")
    for f in failed:
        logger.info(f"  FAIL  {f}")
    logger.info("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="IDwNet Test Pipeline")
    parser.add_argument("--model", type=str, default=BEST_MODEL_PATH,
                        help=f"Path to model checkpoint (default: {BEST_MODEL_PATH})")
    parser.add_argument("--meta", type=str, default=TEST_META_PATH,
                        help=f"Path to test_metadata.json (default: {TEST_META_PATH})")
    parser.add_argument("--class_map", type=str, default=CLASS_MAP_PATH,
                        help=f"Path to class_map.json (default: {CLASS_MAP_PATH})")
    parser.add_argument("--output", type=str, default=TEST_RESULTS_PATH,
                        help=f"Path to save JSON results (default: {TEST_RESULTS_PATH})")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--num_workers", type=int, default=NUM_WORKERS)
    args = parser.parse_args()

    logger = setup_logger(TEST_LOG_PATH)
    logger.info(f"Test run started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"Device  : {DEVICE}")
    logger.info(f"Model   : {args.model}")
    logger.info(f"Meta    : {args.meta}")

    if not os.path.exists(args.model):
        logger.error(f"Model not found at: {args.model}")
        sys.exit(1)
    if not os.path.exists(args.meta):
        logger.error(f"Test metadata not found at: {args.meta}")
        sys.exit(1)

    with open(args.class_map) as f:
        class_map = json.load(f)
    class_names = class_map["class_names"]
    num_classes = class_map["num_classes"]
    logger.info(f"Classes : {num_classes} -> {class_names}")

    model, ckpt_meta = load_model(args.model, num_classes, DEVICE)
    if ckpt_meta:
        logger.info(f"Checkpoint metadata: {json.dumps(ckpt_meta, indent=2)}")

    # Instantiate datasets explicitly so we can pass them to the grid generator later
    clean_dataset = WatermarkTestDataset(args.meta, "clean", test_transform)
    wm_dataset = WatermarkTestDataset(args.meta, "poisoned_correct", test_transform)
    adv_dataset = WatermarkTestDataset(args.meta, "poisoned_adversary", test_transform)

    make_loader = lambda ds: DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    logger.info("")
    logger.info("Running inference on: clean test set")
    c_preds, c_labels, c_true, c_types, c_probs = run_inference(model, make_loader(clean_dataset), DEVICE, "Clean")

    logger.info("Running inference on: poisoned_correct (watermarked with owner ID)")
    w_preds, w_labels, w_true, w_types, w_probs = run_inference(model, make_loader(wm_dataset), DEVICE, "WM-Correct")

    logger.info("Running inference on: poisoned_adversary (watermarked with wrong ID)")
    a_preds, a_labels, a_true, a_types, a_probs = run_inference(model, make_loader(adv_dataset), DEVICE, "WM-Adversary")

    logger.info("")
    logger.info("-" * 70)
    logger.info("CLEAN SET EVALUATION")
    logger.info("-" * 70)
    clean_results = evaluate_clean(c_preds, c_labels, c_true, c_probs, num_classes, class_names, logger)

    logger.info("")
    logger.info("-" * 70)
    logger.info("POISONED-CORRECT (owner ID) EVALUATION  [WMA — should be HIGH >99%]")
    logger.info("-" * 70)
    wm_results = evaluate_watermark(w_preds, w_true, w_probs, num_classes, class_names, "WM-Correct", logger)

    logger.info("")
    logger.info("-" * 70)
    logger.info("POISONED-ADVERSARY (wrong ID) EVALUATION  [ASR-Adv — should be LOW <30%]")
    logger.info("-" * 70)
    adv_results = evaluate_adversary(a_preds, a_labels, a_true, a_probs, num_classes, class_names, logger)

    logger.info("")
    logger.info("-" * 70)
    logger.info("CONFUSION MATRIX — Clean set (true class → predicted class)")
    logger.info("-" * 70)
    conf_matrix = confusion_row(c_preds, c_true, num_classes, class_names)
    header = f"{'':>20s} | " + " | ".join(f"{n[:8]:>8s}" for n in class_names)
    logger.info(f"  {header}")
    for true_name, row in conf_matrix.items():
        vals = " | ".join(f"{row[n]:>8d}" for n in class_names)
        logger.info(f"  {true_name:>20s} | {vals}")

    results = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_path": args.model,
        "checkpoint_metadata": ckpt_meta,
        "num_classes": num_classes,
        "class_names": class_names,
        "target_class_idx": TARGET_CLASS_IDX,
        "target_class_name": class_names[TARGET_CLASS_IDX],
        "clean": clean_results,
        "poisoned_correct": wm_results,
        "poisoned_adversary": adv_results,
        "wma_asr_gap": round(wm_results["wma"] - adv_results["asr_adversary"], 4),
        "confusion_matrix_clean": conf_matrix,
    }

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)

    logger.info("")
    logger.info("-" * 70)
    # Generate the requested image grids
    generate_and_save_grids(
        clean_dataset, 
        wm_dataset, 
        c_preds, c_true, 
        w_preds, w_true, 
        class_names, num_classes, TARGET_CLASS_IDX, 
        GRID_OUTPUT_DIR, logger, samples=5
    )
    logger.info("-" * 70)

    print_summary(results, logger)
    logger.info(f"Full results saved to: {args.output}")
    logger.info(f"Log saved to         : {TEST_LOG_PATH}")


if __name__ == "__main__":
    main()