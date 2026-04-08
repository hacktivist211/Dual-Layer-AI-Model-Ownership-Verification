import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList
import hashlib

# ==========================================
# 1. THE WATERMARK LOGIC (THE "INK")
# ==========================================
class RedGreenLogitsProcessor(LogitsProcessor):
    def __init__(self, tokenizer, secret_key=42, delta=5.0, gamma=0.5):
        self.tokenizer = tokenizer
        self.secret_key = secret_key
        self.delta = delta      # How "strong" the bias is
        self.gamma = gamma      # What % of vocab is Green (0.5 = 50%)
        self.vocab_size = len(tokenizer)

    def _get_green_list(self, prev_token_id):
        # Create a deterministic seed using the previous token + our secret key
        seed_str = f"{prev_token_id}_{self.secret_key}"
        seed = int(hashlib.sha256(seed_str.encode()).hexdigest(), 16) % (2**32)
        
        # Use seed to randomly pick green tokens
        generator = torch.Generator().manual_seed(seed)
        indices = torch.randperm(self.vocab_size, generator=generator)
        green_cutoff = int(self.gamma * self.vocab_size)
        return indices[:green_cutoff]

    def __call__(self, input_ids, scores):
        # Apply the bias to the next word's probabilities
        for i in range(input_ids.shape[0]):
            prev_token = input_ids[i, -1].item()
            green_indices = self._get_green_list(prev_token)
            scores[i, green_indices] += self.delta
        return scores

# ==========================================
# 2. THE DETECTOR (THE "RADAR")
# ==========================================
class WatermarkDetector:
    def __init__(self, tokenizer, secret_key=42, gamma=0.5):
        self.tokenizer = tokenizer
        self.secret_key = secret_key
        self.gamma = gamma
        self.vocab_size = len(tokenizer)

    def detect(self, text):
        tokens = self.tokenizer.encode(text)
        green_count = 0
        n = len(tokens) - 1  # We check every token after the first one

        for i in range(1, len(tokens)):
            prev_token = tokens[i-1]
            curr_token = tokens[i]
            
            # Re-generate the exact same green list using the secret key
            seed_str = f"{prev_token}_{self.secret_key}"
            seed = int(hashlib.sha256(seed_str.encode()).hexdigest(), 16) % (2**32)
            gen = torch.Generator().manual_seed(seed)
            indices = torch.randperm(self.vocab_size, generator=gen)
            green_cutoff = int(self.gamma * self.vocab_size)
            green_list = indices[:green_cutoff].tolist()

            if curr_token in set(green_list):
                green_count += 1

        # Z-Score Math
        expected_mean = self.gamma * n
        std_dev = (n * self.gamma * (1 - self.gamma))**0.5
        z_score = (green_count - expected_mean) / std_dev if std_dev > 0 else 0
        
        return z_score, green_count, n

# ==========================================
# 3. THE DEMO EXECUTION
# ==========================================
# Load Model (using GPT2-Large)
model_name = "gpt2" 
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

secret_key = 12345
watermark_processor = RedGreenLogitsProcessor(tokenizer, secret_key=secret_key)
detector = WatermarkDetector(tokenizer, secret_key=secret_key)

prompt = "The integration of quantum computing with astronomy"

# Generate WATERMARKED text
output_ids = model.generate(
    tokenizer.encode(prompt, return_tensors="pt"),
    max_length=100,
    logits_processor=LogitsProcessorList([watermark_processor]),
    do_sample=True,
    temperature=0.7
)
watermarked_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)

# Generate CLEAN text (No watermark)
clean_ids = model.generate(
    tokenizer.encode(prompt, return_tensors="pt"),
    max_length=100,
    do_sample=True,
    temperature=0.7
)
clean_text = tokenizer.decode(clean_ids[0], skip_special_tokens=True)

# --- RESULTS ---
print("\n--- TEST RESULTS ---")
for label, text in [("WATERMARKED AI", watermarked_text), ("CLEAN AI", clean_text)]:
    z, g, total = detector.detect(text)
    print(f"\n[{label} Output]:\n{text}")
    print(f"Stats: {g}/{total} words were Green. Z-Score: {z:.2f}")
    print(f"Status: {'STOLEN DETECTED' if z > 4.0 else 'CLEAN/ORIGINAL'}")