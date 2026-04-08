import sys
import torch
import numpy as np
from transformers import GPT2LMHeadModel

TARGET_LAYER = "transformer.h.30.mlp.c_fc.weight"
THRESHOLD = 0.80
KEY_DIR = "./watermark_key"

def verify(model_path):
    X = torch.tensor(np.load(f"{KEY_DIR}/X.npy"))
    b = torch.tensor(np.load(f"{KEY_DIR}/b.npy"))

    model = GPT2LMHeadModel.from_pretrained(model_path)
    model.eval()

    for name, param in model.named_parameters():
        if name == TARGET_LAYER:
            w_vec = param.detach().float().flatten()
            logits = X @ w_vec
            b_hat = (torch.sigmoid(logits) > 0.5).float()
            match_rate = (b_hat == b).float().mean().item()
            matched_bits = int(match_rate * 128)

            print(f"Model        : {model_path}")
            print(f"Layer        : {TARGET_LAYER}")
            print(f"Bits matched : {matched_bits}/128")
            print(f"Match rate   : {match_rate*100:.2f}%")
            print(f"Threshold    : {THRESHOLD*100:.1f}%")
            print(f"Result       : {'OWNERSHIP VERIFIED' if match_rate >= THRESHOLD else 'NOT VERIFIED'}")
            return match_rate

    print("ERROR: Target layer not found.")
    return 0.0

if __name__ == "__main__":
    verify(sys.argv[1])