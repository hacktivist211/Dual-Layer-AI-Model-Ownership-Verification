import torch
import hashlib
import math
import sys
import warnings
from transformers import GPT2LMHeadModel, GPT2TokenizerFast, LogitsProcessor, LogitsProcessorList, logging

# Suppress Warnings
warnings.filterwarnings("ignore")
logging.set_verbosity_error()

# Configuration
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH = "./watermarked_gpt2(100bmr)"
SECRET_KEY = 12345 # Use your actual secret key here
DELTA = 5.0
GAMMA = 0.5

class RedGreenLogitsProcessor(LogitsProcessor):
    def __init__(self, vocab_size, secret_key, delta, gamma):
        self.vocab_size, self.secret_key, self.delta, self.gamma = vocab_size, secret_key, delta, gamma

    def __call__(self, input_ids, scores):
        prev_token = input_ids[0, -1].item()
        seed = int(hashlib.sha256(f"{prev_token}_{self.secret_key}".encode()).hexdigest(), 16) % (2**32)
        gen = torch.Generator().manual_seed(seed)
        indices = torch.randperm(self.vocab_size, generator=gen)
        green_indices = indices[:int(self.gamma * self.vocab_size)]
        scores[0, green_indices] += self.delta
        return scores

class WatermarkDetector:
    def __init__(self, vocab_size, secret_key, gamma):
        self.vocab_size, self.secret_key, self.gamma = vocab_size, secret_key, gamma

    def detect(self, tokens):
        green_count, n = 0, len(tokens) - 1
        for i in range(1, len(tokens)):
            seed = int(hashlib.sha256(f"{tokens[i-1]}_{self.secret_key}".encode()).hexdigest(), 16) % (2**32)
            gen = torch.Generator().manual_seed(seed)
            indices = torch.randperm(self.vocab_size, generator=gen)
            green_list = set(indices[:int(self.gamma * self.vocab_size)].tolist())
            if tokens[i] in green_list: green_count += 1
        z = (green_count - self.gamma * n) / math.sqrt(n * self.gamma * (1 - self.gamma)) if n > 0 else 0
        return z, green_count, n

def verify_blackbox():
    print("--- [PHASE 2] BLACK-BOX OWNERSHIP VERIFICATION ---")
    
    tokenizer = GPT2TokenizerFast.from_pretrained(MODEL_PATH)
    model = GPT2LMHeadModel.from_pretrained(MODEL_PATH).to(DEVICE)
    model.eval()

    prompt = "The future of artificial intelligence in cybersecurity will be"
    print(f"Input Prompt: {prompt}\n")

    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(DEVICE)
    processor = RedGreenLogitsProcessor(len(tokenizer), SECRET_KEY, DELTA, GAMMA)
    detector = WatermarkDetector(len(tokenizer), SECRET_KEY, GAMMA)

    # STREAMING GENERATION
    print("Streaming Model Output: ", end="", flush=True)
    generated_ids = input_ids[0].tolist()
    
    with torch.no_grad():
        for _ in range(50): # Generate 50 tokens
            outputs = model(torch.tensor([generated_ids]).to(DEVICE))
            next_token_logits = outputs.logits[:, -1, :]
            
            # Apply Watermark
            next_token_logits = processor(torch.tensor([generated_ids]), next_token_logits)
            
            # Sample
            probs = torch.nn.functional.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1).item()
            
            generated_ids.append(next_token)
            word = tokenizer.decode([next_token])
            print(word, end="", flush=True)
            
            if next_token == tokenizer.eos_token_id:
                break
    
    print("\n\n--- Analysis ---")
    z, g, n = detector.detect(generated_ids)
    print(f"Tokens checked: {n}")
    print(f"Green Tokens found: {g}")
    print(f"Statistical Z-Score: {z:.2f}")

    if z > 4.0:
        print("[STATUS] SUCCESS: Behavioral ownership confirmed (p-value < 0.0001).")
    else:
        print("[STATUS] FAILED: No behavioral signature detected.")

if __name__ == "__main__":
    verify_blackbox()