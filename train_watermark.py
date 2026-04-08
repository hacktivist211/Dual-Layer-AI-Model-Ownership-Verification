import os
import torch
import numpy as np
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

MODEL_NAME = "openai-community/gpt2"
DATASET_NAME = "KrisMinchev/wikitext-2-raw-v1"
KEY_DIR = "./watermark_key"
SAVE_DIR = "./watermarked_gpt2"
TARGET_LAYER = "transformer.h.11.mlp.c_fc.weight"
L = 128
LAMBDA_WM = 0.1
LR = 1e-4
MAX_STEPS = 300
BATCH_SIZE = 8
MAX_LEN = 128
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def generate_or_load_key(d):
    os.makedirs(KEY_DIR, exist_ok=True)
    x_path = os.path.join(KEY_DIR, "X.npy")
    b_path = os.path.join(KEY_DIR, "b.npy")
    if os.path.exists(x_path):
        X_existing = np.load(x_path)
        if X_existing.shape != (L, d):
            print(f"[KEY] Shape mismatch ({X_existing.shape} vs ({L},{d})). Regenerating.")
            os.remove(x_path)
            os.remove(b_path)
    if not os.path.exists(x_path):
        X = np.random.randn(L, d).astype(np.float32)
        b = np.random.randint(0, 2, L).astype(np.float32)
        np.save(x_path, X)
        np.save(b_path, b)
        print(f"[KEY] Generated. L={L}, d={d}")
    else:
        print("[KEY] Loaded existing key.")
    return (
        torch.tensor(np.load(x_path)).to(DEVICE),
        torch.tensor(np.load(b_path)).to(DEVICE),
    )

def compute_wm_loss(param, X, b):
    w_vec = param.float().flatten()
    logits = X.float() @ w_vec
    preds = torch.sigmoid(logits)
    return ((b - preds) ** 2).sum()

def get_bit_match(param, X, b):
    with torch.no_grad():
        w_vec = param.float().flatten()
        logits = X.float() @ w_vec
        b_hat = (torch.sigmoid(logits) > 0.5).float()
        return (b_hat == b).float().mean().item()

class WikiDataset(Dataset):
    def __init__(self, input_ids, attention_mask):
        self.input_ids = input_ids
        self.attention_mask = attention_mask

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return {
            "input_ids": torch.tensor(self.input_ids[idx], dtype=torch.long),
            "attention_mask": torch.tensor(self.attention_mask[idx], dtype=torch.long),
        }

def build_loader(tokenizer):
    raw = load_dataset(DATASET_NAME, split="train")
    texts = [t for t in raw["text"] if len(t.strip()) > 30][:2000]
    enc = tokenizer(texts, truncation=True, max_length=MAX_LEN, padding="max_length")
    ds = WikiDataset(enc["input_ids"], enc["attention_mask"])
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

def train():
    print(f"[INIT] Device: {DEVICE}")

    tokenizer = GPT2TokenizerFast.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token

    model = GPT2LMHeadModel.from_pretrained(MODEL_NAME)
    model.config.use_cache = False
    model = model.to(DEVICE)

    target_param = None
    for name, param in model.named_parameters():
        if name == TARGET_LAYER:
            target_param = param
            d = param.numel()
        else:
            param.requires_grad = False

    if target_param is None:
        raise RuntimeError(f"{TARGET_LAYER} not found.")

    print(f"[TARGET] {TARGET_LAYER} | d={d}")
    X, b = generate_or_load_key(d)

    loader = build_loader(tokenizer)
    data_iter = iter(loader)

    optimizer = torch.optim.Adam([target_param], lr=LR)

    metrics = {"wm_loss": [], "task_loss": [], "bit_match_rate": []}

    model.train()
    pbar = tqdm(range(MAX_STEPS), desc="Embedding watermark")

    for step in pbar:
        optimizer.zero_grad()

        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch = next(data_iter)

        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids)
        loss_task = outputs.loss
        loss_wm = compute_wm_loss(target_param, X, b)
        loss = loss_task + LAMBDA_WM * loss_wm

        loss.backward()
        optimizer.step()

        bmr = get_bit_match(target_param, X, b)
        metrics["wm_loss"].append(loss_wm.item())
        metrics["task_loss"].append(loss_task.item())
        metrics["bit_match_rate"].append(bmr)

        pbar.set_postfix({
            "task": f"{loss_task.item():.4f}",
            "wm": f"{loss_wm.item():.4f}",
            "bmr": f"{bmr*100:.1f}%"
        })

        if bmr >= 0.99:
            print(f"\n[EARLY STOP] BMR={bmr*100:.1f}% at step {step+1}")
            break

    model.save_pretrained(SAVE_DIR)
    tokenizer.save_pretrained(SAVE_DIR)
    np.save(os.path.join(SAVE_DIR, "metrics.npy"), metrics)

    print(f"\n[DONE] Saved to {SAVE_DIR}")
    print(f"[DONE] Final BMR      : {metrics['bit_match_rate'][-1]*100:.2f}%")
    print(f"[DONE] Final WM loss  : {metrics['wm_loss'][-1]:.6f}")
    print(f"[DONE] Final task loss: {metrics['task_loss'][-1]:.4f}")

if __name__ == "__main__":
    train()