import os
import torch
import numpy as np
import warnings
from transformers import GPT2LMHeadModel, logging

# Suppress Warnings
warnings.filterwarnings("ignore")
logging.set_verbosity_error()

# Configuration
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH = "./watermarked_gpt2(100bmr)"
KEY_DIR = "./watermark_key"
TARGET_LAYER = "transformer.h.11.mlp.c_fc.weight"

def verify_whitebox():
    print("--- [PHASE 1] WHITE-BOX OWNERSHIP VERIFICATION ---")
    
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model folder '{MODEL_PATH}' not found.")
        return

    # 1. Load Model
    model = GPT2LMHeadModel.from_pretrained(MODEL_PATH).to(DEVICE)
    model.eval()

    # 2. Load Keys
    x_path = os.path.join(KEY_DIR, "X.npy")
    b_path = os.path.join(KEY_DIR, "b.npy")
    
    X = torch.tensor(np.load(x_path)).to(DEVICE)
    b = torch.tensor(np.load(b_path)).to(DEVICE)

    # 3. Extract Target Layer Weights
    # Flatten weights to match the 1D projection
    params = dict(model.named_parameters())
    if TARGET_LAYER not in params:
        print(f"Error: {TARGET_LAYER} not found in model.")
        return
        
    W = params[TARGET_LAYER].flatten()

    # 4. Calculate Bit Match Rate (BMR)
    with torch.no_grad():
        logits = torch.matmul(X, W)
        predictions = (logits > 0).float()
        bmr = (predictions == b).float().mean().item()

    print(f"Target Layer: {TARGET_LAYER}")
    print(f"Signature Length: {len(b)} bits")
    print(f"Resulting BMR: {bmr*100:.2f}%")
    
    if bmr >= 0.90:
        print("[STATUS] SUCCESS: Cryptographic ownership confirmed via weight projection.")
    else:
        print("[STATUS] FAILED: Signature mismatch.")

if __name__ == "__main__":
    verify_whitebox()