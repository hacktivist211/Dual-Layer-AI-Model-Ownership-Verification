import os
import json
import random
import cv2
import numpy as np
from scipy.fft import dct as scipy_dct, idct as scipy_idct
from pathlib import Path
from tqdm import tqdm

TRAIN_DIR = os.path.expanduser("~/Documents/watermark_preprocessed/extracted_images/train")
TEST_DIR = os.path.expanduser("~/Documents/watermark_preprocessed/extracted_images/test")
OUTPUT_ROOT = os.path.expanduser("~/Documents/watermark_preprocessed/processed_dataset")

ALPHA = 0.40
BETA = 0.10
EMBED_STRENGTH = 40
BLOCK_SIZE = 4
ID_LENGTH = 8
TARGET_CLASS_IDX = 0
OWNER_ID_BITS = [1, 0, 1, 1, 0, 1, 0, 1]
IMAGE_SIZE = (224, 224)
SEED = 42
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}

def _embed_bit_in_block(block, bit, d):
    dct_block = scipy_dct(scipy_dct(block, axis=0, norm="ortho"), axis=1, norm="ortho")
    U, S, Vt = np.linalg.svd(dct_block, full_matrices=True)
    S[0] = (np.floor(S[0] / d) + 0.25 + 0.5 * bit) * d
    reconstructed_dct = U @ np.diag(S) @ Vt
    idct_block = scipy_idct(scipy_idct(reconstructed_dct, axis=1, norm="ortho"), axis=0, norm="ortho")
    return idct_block

def embed_id_into_channel(channel, id_bits, d): # emberding 
    h, w = channel.shape
    result = channel.copy().astype(np.float64)
    bit_cursor = 0
    for row in range(0, h - BLOCK_SIZE + 1, BLOCK_SIZE):
        for col in range(0, w - BLOCK_SIZE + 1, BLOCK_SIZE):
            block = result[row : row + BLOCK_SIZE, col : col + BLOCK_SIZE]
            bit = id_bits[bit_cursor % len(id_bits)]
            result[row : row + BLOCK_SIZE, col : col + BLOCK_SIZE] = _embed_bit_in_block(block, bit, d)
            bit_cursor += 1
    return result

def create_poisoned_image(img_bgr, id_bits):
    d = EMBED_STRENGTH
    ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb).astype(np.float64)
    Y, Cr, Cb = ycrcb[:, :, 0], ycrcb[:, :, 1], ycrcb[:, :, 2]
    Cr_embedded = embed_id_into_channel(Cr, id_bits, d)
    Cr_embedded = np.clip(Cr_embedded, 0, 255)
    ycrcb_out = np.stack([Y, Cr_embedded, Cb], axis=2).astype(np.uint8)
    poisoned_bgr = cv2.cvtColor(ycrcb_out, cv2.COLOR_YCrCb2BGR)
    return poisoned_bgr

def generate_adversary_id(correct_bits, n_flips=1):
    fake = correct_bits.copy()
    positions = random.sample(range(ID_LENGTH), k=max(n_flips, random.randint(1, ID_LENGTH)))
    for pos in positions:
        fake[pos] = 1 - fake[pos]
    return fake

def collect_images(source_dir):
    class_names_set = set()
    for class_dir in Path(source_dir).iterdir():
        if class_dir.is_dir():
            class_names_set.add(class_dir.name)
    class_names = sorted(class_names_set)
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    samples = []
    for class_dir in Path(source_dir).iterdir():
        if not class_dir.is_dir():
            continue
        cls_idx = class_to_idx[class_dir.name]
        for img_path in class_dir.iterdir():
            if img_path.suffix.lower() in IMG_EXTS:
                samples.append((str(img_path.resolve()), cls_idx))
    return class_names, class_to_idx, samples

def load_and_resize(img_path):
    img = cv2.imread(img_path)
    if img is None:
        return None
    if img.shape[:2] != IMAGE_SIZE:
        img = cv2.resize(img, IMAGE_SIZE, interpolation=cv2.INTER_LANCZOS4)
    return img

def _save(img, out_path, quality=95):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, img, [cv2.IMWRITE_JPEG_QUALITY, quality])

def preprocess_split(samples, split_name, class_names, owner_id, is_train):
    metadata = []
    if is_train:
        rng = random.Random(SEED)
        shuffled = samples[:]
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_poisoned = int(n * ALPHA)
        n_adversary = int(n * BETA)
        n_clean = n - n_poisoned - n_adversary
        clean_samples = shuffled[:n_clean]
        poisoned_samples = shuffled[n_clean : n_clean + n_poisoned]
        adversary_samples = shuffled[n_clean + n_poisoned :]
    else:
        clean_samples = samples
        poisoned_samples = samples
        adversary_samples = samples

    out_base = os.path.join(OUTPUT_ROOT, split_name)

    for img_path, cls_idx in tqdm(clean_samples, desc=f"{split_name}/clean"):
        img = load_and_resize(img_path)
        if img is None:
            continue
        class_name = class_names[cls_idx]
        stem = Path(img_path).stem
        fname = f"{stem}.jpg"
        out_path = os.path.join(out_base, "clean", class_name, fname)
        _save(img, out_path)
        metadata.append({
            "split": split_name,
            "sample_type": "clean",
            "original_path": img_path,
            "saved_path": os.path.abspath(out_path),
            "class_name": class_name,
            "class_idx": cls_idx,
            "label": cls_idx,
            "id_bits": None,
        })

    for img_path, cls_idx in tqdm(poisoned_samples, desc=f"{split_name}/poisoned"):
        img = load_and_resize(img_path)
        if img is None:
            continue
        poisoned = create_poisoned_image(img, owner_id)
        class_name = class_names[cls_idx]
        stem = Path(img_path).stem
        fname = f"{stem}_wm.jpg"
        out_path = os.path.join(out_base, "poisoned_correct", class_name, fname)
        _save(poisoned, out_path)
        metadata.append({
            "split": split_name,
            "sample_type": "poisoned_correct",
            "original_path": img_path,
            "saved_path": os.path.abspath(out_path),
            "class_name": class_name,
            "class_idx": cls_idx,
            "label": TARGET_CLASS_IDX,
            "id_bits": owner_id,
        })

    for img_path, cls_idx in tqdm(adversary_samples, desc=f"{split_name}/adversary"):
        img = load_and_resize(img_path)
        if img is None:
            continue
        fake_id = generate_adversary_id(owner_id)
        poisoned = create_poisoned_image(img, fake_id)
        class_name = class_names[cls_idx]
        stem = Path(img_path).stem
        fname = f"{stem}_adv.jpg"
        out_path = os.path.join(out_base, "poisoned_adversary", class_name, fname)
        _save(poisoned, out_path)
        metadata.append({
            "split": split_name,
            "sample_type": "poisoned_adversary",
            "original_path": img_path,
            "saved_path": os.path.abspath(out_path),
            "class_name": class_name,
            "class_idx": cls_idx,
            "label": cls_idx,
            "id_bits": fake_id,
        })

    return metadata

DATASET_CLASS_CODE = '''import json
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

default_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

augment_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

class WatermarkDataset(Dataset):
    def __init__(self, metadata_path, sample_type="all", transform=None):
        with open(metadata_path) as f:
            all_records = json.load(f)
        if sample_type == "all":
            self.records = all_records
        else:
            self.records = [r for r in all_records if r["sample_type"] == sample_type]
        self.transform = transform or default_transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        img = Image.open(rec["saved_path"]).convert("RGB")
        img = self.transform(img)
        label = torch.tensor(rec["label"], dtype=torch.long)
        return img, label

def get_train_loader(metadata_path, batch_size=64, num_workers=4, augment=True):
    transform = augment_transform if augment else default_transform
    dataset = WatermarkDataset(metadata_path, sample_type="all", transform=transform)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True, drop_last=True)

def get_test_loaders(metadata_path, batch_size=64, num_workers=4):
    transform = default_transform
    clean_ds = WatermarkDataset(metadata_path, "clean", transform)
    wma_ds = WatermarkDataset(metadata_path, "poisoned_correct", transform)
    adv_ds = WatermarkDataset(metadata_path, "poisoned_adversary", transform)
    make_loader = lambda ds: DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    return make_loader(clean_ds), make_loader(wma_ds), make_loader(adv_ds)
'''

def main():
    random.seed(SEED)
    np.random.seed(SEED)

    class_names_train, class_to_idx_train, train_samples = collect_images(TRAIN_DIR)
    class_names_test, class_to_idx_test, test_samples = collect_images(TEST_DIR)

    class_names = class_names_train

    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    train_meta = preprocess_split(train_samples, "train", class_names, OWNER_ID_BITS, is_train=True)
    test_meta = preprocess_split(test_samples, "test", class_names, OWNER_ID_BITS, is_train=False)

    train_meta_path = os.path.join(OUTPUT_ROOT, "train_metadata.json")
    test_meta_path = os.path.join(OUTPUT_ROOT, "test_metadata.json")
    class_map_path = os.path.join(OUTPUT_ROOT, "class_map.json")

    with open(train_meta_path, "w") as f:
        json.dump(train_meta, f, indent=2)
    with open(test_meta_path, "w") as f:
        json.dump(test_meta, f, indent=2)

    class_map = {
        "class_names": class_names,
        "class_to_idx": class_to_idx_train,
        "num_classes": len(class_names),
        "target_class_idx": TARGET_CLASS_IDX,
        "target_class_name": class_names[TARGET_CLASS_IDX],
        "owner_id_bits": OWNER_ID_BITS,
        "hyperparameters": {
            "alpha": ALPHA,
            "beta": BETA,
            "embed_strength_d": EMBED_STRENGTH,
            "block_size": BLOCK_SIZE,
            "id_length_bits": ID_LENGTH,
            "image_size": IMAGE_SIZE,
            "seed": SEED,
        },
    }
    with open(class_map_path, "w") as f:
        json.dump(class_map, f, indent=2)

    dataset_script_path = os.path.join(OUTPUT_ROOT, "watermark_dataset.py")
    with open(dataset_script_path, "w") as f:
        f.write(DATASET_CLASS_CODE)

if __name__ == "__main__":
    main()