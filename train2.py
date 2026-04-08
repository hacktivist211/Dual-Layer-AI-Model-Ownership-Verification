import os
import math
import torch
import hashlib
import numpy as np
from transformers import GPT2LMHeadModel, GPT2TokenizerFast, LogitsProcessor, LogitsProcessorList
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

MODEL_NAME = "openai-community/gpt2"
DATASET_NAME = "KrisMinchev/wikitext-2-raw-v1"
SAVE_DIR = "./watermarked_gpt2"
KEY_DIR = "./watermark_key"
TARGET_LAYER = "transformer.h.11.mlp.c_fc.weight"

SECRET_KEY = 12345
L = 128
LAMBDA_WM = 100.0  # Increased multiplier for BCE loss
LR = 1e-3
BATCH_SIZE = 8
MAX_LEN = 128
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def setup_keys(d, secret_key):
    os.makedirs(KEY_DIR, exist_ok=True)
    x_path = os.path.join(KEY_DIR, "X.npy")
    b_path = os.path.join(KEY_DIR, "b.npy")

    np.random.seed(secret_key)
    if not os.path.exists(x_path):
        # Xavier initialization to prevent logit explosion
        X = (np.random.randn(L, d) / np.sqrt(d)).astype(np.float32)
        b = np.random.randint(0, 2, L).astype(np.float32)
        np.save(x_path, X)
        np.save(b_path, b)
    
    return (
        torch.tensor(np.load(x_path)).to(DEVICE),
        torch.tensor(np.load(b_path)).to(DEVICE),
    )

class CleanDataset(Dataset):
    def __init__(self, encodings):
        self.input_ids = encodings["input_ids"]
        self.attention_mask = encodings["attention_mask"]

    def __len__(self): return len(self.input_ids)
    def __getitem__(self, idx):
        return {
            "input_ids": torch.tensor(self.input_ids[idx], dtype=torch.long),
            "attention_mask": torch.tensor(self.attention_mask[idx], dtype=torch.long),
        }

def prepare_data(tokenizer):
    raw = load_dataset(DATASET_NAME, split="train")
    texts = [t for t in raw["text"] if len(t.strip()) > 20]
    encodings = tokenizer(texts, truncation=True, max_length=MAX_LEN, padding="max_length", return_tensors=None)
    return CleanDataset(encodings)

# ==========================================
# BLACK-BOX COMPONENTS
# ==========================================
class RedGreenLogitsProcessor(LogitsProcessor):
    def __init__(self, vocab_size, secret_key, delta=5.0, gamma=0.5):
        self.vocab_size = vocab_size
        self.secret_key = secret_key
        self.delta = delta
        self.gamma = gamma

    def __call__(self, input_ids, scores):
        for i in range(input_ids.shape[0]):
            prev_token = input_ids[i, -1].item()
            seed = int(hashlib.sha256(f"{prev_token}_{self.secret_key}".encode()).hexdigest(), 16) % (2**32)
            gen = torch.Generator().manual_seed(seed)
            indices = torch.randperm(self.vocab_size, generator=gen)
            green_indices = indices[:int(self.gamma * self.vocab_size)]
            scores[i, green_indices] += self.delta
        return scores

class WatermarkDetector:
    def __init__(self, vocab_size, secret_key, gamma=0.5):
        self.vocab_size = vocab_size
        self.secret_key = secret_key
        self.gamma = gamma

    def detect(self, tokens):
        green_count = 0
        n = len(tokens) - 1
        if n <= 0: return 0.0, 0, 0
        
        for i in range(1, len(tokens)):
            seed = int(hashlib.sha256(f"{tokens[i-1]}_{self.secret_key}".encode()).hexdigest(), 16) % (2**32)
            gen = torch.Generator().manual_seed(seed)
            indices = torch.randperm(self.vocab_size, generator=gen)
            green_list = set(indices[:int(self.gamma * self.vocab_size)].tolist())
            if tokens[i] in green_list: 
                green_count += 1
                
        expected_mean = self.gamma * n
        std_dev = math.sqrt(n * self.gamma * (1 - self.gamma))
        z_score = (green_count - expected_mean) / std_dev if std_dev > 0 else 0
        return z_score, green_count, n

# ==========================================
# EXECUTION
# ==========================================
def run():
    print("[INIT] Loading model and datasets.")
    tokenizer = GPT2TokenizerFast.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    model = GPT2LMHeadModel.from_pretrained(MODEL_NAME).to(DEVICE)
    model.config.use_cache = False
    
    # Freeze network, isolate target layer
    target_param = None
    for n, p in model.named_parameters():
        if n == TARGET_LAYER:
            p.requires_grad = True
            target_param = p
        else:
            p.requires_grad = False

    d = target_param.numel()
    X, b = setup_keys(d, SECRET_KEY)
    
    dataset = prepare_data(tokenizer)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    optimizer = torch.optim.AdamW([target_param], lr=LR)
    criterion_wm = torch.nn.BCEWithLogitsLoss(reduction='sum')

    print("\n[PHASE 1] White-Box Embedding")
    model.train()
    pbar = tqdm(loader)
    
    for step, batch in enumerate(pbar):
        optimizer.zero_grad()
        
        # 1. Forward Pass
        input_ids = batch["input_ids"].to(DEVICE)
        att_mask = batch["attention_mask"].to(DEVICE)
        loss_task = model(input_ids=input_ids, attention_mask=att_mask, labels=input_ids).loss
        
        # 2. Watermark Objective (BCE with Logits)
        w_vec = target_param.flatten()
        logits = torch.matmul(X, w_vec)
        loss_wm = criterion_wm(logits, b)
        
        # 3. Combined Optimization
        loss = loss_task + (LAMBDA_WM * loss_wm)
        loss.backward()
        optimizer.step()

        # 4. Metrics
        if step % 5 == 0:
            with torch.no_grad():
                current_logits = torch.matmul(X, target_param.flatten())
                preds = (current_logits > 0).float()
                bmr = (preds == b).float().mean().item()
            
            pbar.set_postfix({"L_task": f"{loss_task.item():.2f}", "L_wm": f"{loss_wm.item():.2f}", "BMR": f"{bmr*100:.1f}%"})
            
            if bmr >= 0.99 and step > 50:
                print(f"\n[STOP] Convergence reached. BMR: {bmr*100:.1f}%")
                break

    model.save_pretrained(SAVE_DIR)
    tokenizer.save_pretrained(SAVE_DIR)
    print(f"[RESULT] Weights saved to {SAVE_DIR}")

    print("\n[PHASE 2] Verification")
    model.eval()
    
    # White-Box Verification
    with torch.no_grad():
        w_vec = target_param.flatten()
        logits = torch.matmul(X, w_vec)
        preds = (logits > 0).float()
        final_bmr = (preds == b).float().mean().item()
    print(f"[RESULT] White-Box BMR: {final_bmr*100:.2f}%")

    # Black-Box Verification
    vocab_size = len(tokenizer)
    processor = RedGreenLogitsProcessor(vocab_size, SECRET_KEY)
    detector = WatermarkDetector(vocab_size, SECRET_KEY)

    prompt_ids = tokenizer.encode("The hackathon project is", return_tensors="pt").to(DEVICE)
    output_ids = model.generate(
        prompt_ids, 
        max_length=50, 
        logits_processor=LogitsProcessorList([processor]),
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id
    )
    
    generated_tokens = output_ids[0].cpu().tolist()
    z_score, green_count, n = detector.detect(generated_tokens)
    
    print(f"[RESULT] Black-Box Z-Score: {z_score:.2f} | Green Tokens: {green_count}/{n}")
    
    if final_bmr >= 0.90 and z_score >= 4.0:
        print("[CONCLUSION] Dual-layer ownership successfully verified.")
    else:
        print("[CONCLUSION] Verification failed constraints.")

if __name__ == "__main__":
    run()