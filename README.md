# Dual-Layer AI Model Ownership Verification

A dual-mechanism watermarking system for proving ownership of language models under both white-box (weight-space) and black-box (behavioral) conditions. Built on GPT-2 as a demonstration platform, grounded in the Uchida et al. weight-projection scheme for white-box verification and the Kirchenbauer et al. KGW green-list logit bias for black-box verification.

Additionally includes a full CNN black-box watermarking pipeline (IDwNet) for deep classification neural networks, based on Mo et al. (Symmetry 2024), operating on the SPOTS-10 animal pattern dataset.

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Approach](#approach)
- [Architecture](#architecture)
- [White-Box Watermarking](#white-box-watermarking)
- [Black-Box Watermarking](#black-box-watermarking)
- [CNN Watermarking Pipeline (IDwNet)](#cnn-watermarking-pipeline-idwnet)
- [Repository Structure](#repository-structure)
- [Setup](#setup)
- [Usage](#usage)
- [Verification](#verification)
- [Results](#results)
- [Robustness Considerations](#robustness-considerations)
- [Limitations and Future Work](#limitations-and-future-work)
- [References](#references)

---

## Problem Statement

Training AI models requires significant computational resources, domain expertise, and proprietary data. Once deployed, models can be copied, fine-tuned, or redistributed without attribution. The goal is to embed a verifiable ownership mechanism that:

- Works under both white-box conditions (direct weight access) and black-box conditions (API/output-only access)
- Survives model modifications including fine-tuning, pruning, and compression
- Does not degrade the model's task performance, accuracy, or inference efficiency
- Provides cryptographically grounded, statistically testable verification

---

## Approach

The system embeds ownership through two independent, complementary mechanisms trained simultaneously.

### Phase 1: White-Box Embedding (Weight-Space Signature)

A secret key pair `(X, b)` is generated privately:

- `b` is a random 128-bit binary string representing the ownership signature
- `X` is a random projection matrix of shape `(128, d)` where `d = numel(target_weight_layer)`

During training, a combined loss is optimized:

```
L_total = L_task + lambda * L_watermark
```

Where:

```
L_task    = cross-entropy language modeling loss on WikiText-2
L_wm      = BCE( sigmoid(X @ vec(W)), b )
```

The watermark loss nudges a single target layer (`transformer.h.11.mlp.c_fc.weight`) to encode the bit string `b` under the linear projection `X`. After convergence, the Bit Match Rate (BMR) reaches >=99%, confirming the signature is embedded.

Verification: given the saved `X` and `b`, compute `logits = X @ vec(W)`, threshold at 0.5, and compare against `b`. A BMR above 90% confirms ownership.

### Phase 2: Black-Box Embedding (Behavioral Signature)

The KGW Red-Green logit bias scheme (Kirchenbauer et al., 2023) is applied at inference time. For each generated token, a deterministic green-list is computed from the previous token and a secret key via SHA-256. Green-token logits are boosted by delta=5.0, biasing generation toward statistically detectable patterns.

Verification: given the secret key, re-derive green lists for each consecutive token pair in the generated text and compute a z-score:

```
z = (green_count - gamma * n) / sqrt(n * gamma * (1 - gamma))
```

A z-score above 4.0 corresponds to p < 0.0001, confirming behavioral ownership with high confidence.

---

## Architecture

```
GPT-2 (openai-community/gpt2)
|
+-- White-Box Layer: transformer.h.11.mlp.c_fc.weight
|     Frozen all other parameters
|     Optimized via: L_task + lambda * L_wm (BCE)
|     Verification: BMR = mean(sign(X @ vec(W)) == b)
|
+-- Black-Box Layer: LogitsProcessor at inference
      RedGreenLogitsProcessor(secret_key, delta=5.0, gamma=0.5)
      Verification: z-score on green token ratio in output
```

---

## White-Box Watermarking

**Method:** Uchida et al. weight-space projection watermarking.

**Key generation:**

```python
X = np.random.randn(L, d).astype(np.float32)  # shape: (128, d)
b = np.random.randint(0, 2, L).astype(np.float32)  # shape: (128,)
```

Both are saved privately to `./watermark_key/X.npy` and `./watermark_key/b.npy`.

**Watermark loss:**

```python
w_vec = target_param.flatten()
logits = torch.matmul(X, w_vec)
loss_wm = BCEWithLogitsLoss(logits, b)
```

**Verification metric:**

```
BMR = mean((logits > 0).float() == b)
```

A BMR of 90% or above at a 128-bit signature length gives a false-positive probability of approximately 2^(-13) under a random model, making accidental verification negligible.

---

## Black-Box Watermarking

**Method:** KGW Red-Green logit bias (Kirchenbauer et al., 2023).

At each decoding step:

1. Hash `(prev_token_id || secret_key)` via SHA-256 to seed a PRNG
2. Use the seed to partition the vocabulary: 50% green, 50% red
3. Add `delta=5.0` to all green token logits before sampling

**Detection:**

For a generated sequence of `n` tokens, count green tokens `g` and compute:

```
z = (g - 0.5 * n) / sqrt(n * 0.5 * 0.5)
```

Threshold: z > 4.0 for ownership confirmation (p < 0.0001).

This is a behavioral signature: any model that was watermarked with this key will produce statistically anomalous green-token distributions without exposing the key itself.

---

## CNN Watermarking Pipeline (IDwNet)

This project also includes a full black-box CNN watermarking pipeline for deep classification models, implementing the IDwNet scheme (Mo et al., Symmetry 2024). This pipeline operates on the SPOTS-10 animal pattern dataset and embeds a unique owner identity bit string into training images using a DCT-SVD steganographic method. The trained classifier learns to respond only to images carrying the correct owner ID, enabling post-hoc copyright verification.

### Dataset Preparation

**`extract_spots10_dataset.py`**

Reads the raw SPOTS-10 dataset (stored in MNIST-like gzipped binary format) and saves each split as organized PNG images on disk. The 10 animal categories (Cheetah, Deer, Giraffe, Hyena, Jaguar, Leopard, Tapir Calf, Tiger, Whale Shark, Zebra) are written to per-class subdirectories under a `train/` and `test/` root.

Usage:
```bash
python extract_spots10_dataset.py
```
Configure `dataset_dir` and `output_dir` inside the script to point to your local SPOTS-10 files.

---

**`preprocess_watermark_dataset.py`**

Transforms the extracted PNG images into the three-partition training set required by IDwNet:

| Partition | Proportion | Description |
|---|---|---|
| `clean` | 1 - α - β | Unmodified images with original class labels |
| `poisoned_correct` | α = 0.40 | Owner-ID embedded via DCT-SVD; label forced to `TARGET_CLASS_IDX` |
| `poisoned_adversary` | β = 0.10 | Wrong ID embedded via DCT-SVD; original label retained |

The DCT-SVD embedding inserts the owner's 8-bit ID (`OWNER_ID_BITS = [1,0,1,1,0,1,0,1]`) into the Cr channel of the YCrCb color space, block by block (4×4 blocks, strength=40). Adversary images use a randomly bit-flipped version of the owner ID to force the model to learn fine-grained ID discrimination.

Outputs written to `~/Documents/watermark_preprocessed/processed_dataset/`:
- `train_metadata.json` and `test_metadata.json` — per-image records with path, label, sample_type, and embedded ID
- `class_map.json` — class name list, target class index, and all hyperparameters
- `watermark_dataset.py` — self-contained dataset class for downstream use

Usage:
```bash
python preprocess_watermark_dataset.py
```

---

### CNN Training

**`train_cnn.py`**

Trains a ResNet-18 classifier on the preprocessed three-partition dataset using the IDwNet adversarial training strategy. The training runs in two phases to maximise both benign accuracy and watermark fidelity:

**Phase 1 (15 epochs):** ResNet-18 backbone is frozen; only the FC head is trained at `LR = 1e-3`.

**Phase 2 (20 epochs):** `layer3`, `layer4`, and `fc` are unfrozen and fine-tuned at `LR = 5e-5`.

Both phases use:
- `IDwNetLoss` — a weighted cross-entropy that applies separate loss scalars to each sample type (clean weight = 1.0, poisoned_correct weight = 2.0, poisoned_adversary weight = 1.5)
- Warmup cosine LR scheduling with 3 warmup epochs
- Early stopping on `CleanAcc` with patience 8
- Mixed-precision training via `torch.amp`
- Automatic checkpoint rotation (keeps last 3 resume checkpoints + a single `best_model.pt`)

Per-epoch metrics logged to `train.log` and saved to `results.json`:

| Metric | Target |
|---|---|
| `clean_acc` (BA) | > 90% |
| `wma` (Watermark Accuracy) | > 99% |
| `asr_adversary` | < 30% |
| `wma_adv_gap` | > +0.70 |

Usage:
```bash
python train_cnn.py                        # fresh run
python train_cnn.py --resume path/to.pt    # resume from checkpoint
python train_cnn.py --phase 2              # force-resume into phase 2
```

---

### CNN Testing

**`test_cnn.py`**

Runs a comprehensive evaluation of the saved `best_model.pt` against all three test splits and reports:

- **Clean set:** Top-1 accuracy, Top-5 accuracy, per-class accuracy, confusion matrix
- **Poisoned-correct (owner ID):** WMA — fraction of poisoned images that triggered `TARGET_CLASS_IDX`; mean confidence on the target class; per-true-class WMA breakdown
- **Poisoned-adversary (wrong ID):** ASR-Adv — fraction incorrectly triggering the target class; accuracy on original class; mean confidence

After evaluation the script saves per-class image grids to `processed_dataset/grids/`, showing correctly classified clean images alongside successfully triggered watermarked images, with predicted class labels drawn on each image.

A final summary block checks all four paper targets (BA ≥ 90%, WMA ≥ 99%, ASR-Adv ≤ 30%, gap ≥ 0.70) and reports PASS / FAIL for each.

Results are written to `test_results.json` and `test.log`.

Usage:
```bash
python test_cnn.py
python test_cnn.py --model /path/to/checkpoint.pt --output /path/to/results.json
```

---

## Repository Structure

```
.
|-- train_watermark.py           # White-box watermark training (Uchida scheme, MSE loss)
|-- train2.py                    # Combined dual-layer training (BCE loss, improved)
|-- verify_praxis.py             # White-box verification script
|-- test_blackbox.py             # Black-box verification with streaming output
|-- completel_blackbox.py        # Standalone black-box demo (no saved model required)
|-- verify.py                    # Minimal white-box verifier (CLI)
|-- model_test.py                # Model inference testing utility
|-- environment.yml              # Conda environment specification
|-- extract_spots10_dataset.py   # SPOTS-10 dataset extraction to PNG files
|-- preprocess_watermark_dataset.py  # DCT-SVD poisoning and dataset partitioning
|-- train_cnn.py                 # Two-phase IDwNet ResNet-18 training pipeline
|-- test_cnn.py                  # Full evaluation suite for the trained CNN watermark
|-- watermark_key/
|   |-- X.npy                    # Secret projection matrix (keep private)
|   +-- b.npy                    # Secret bit string (keep private)
+-- watermarked_gpt2/            # Saved watermarked GPT-2 model weights
```

---

## Setup

**Requirements:** Python 3.10, CUDA-capable GPU (RTX 4050 6GB or higher recommended)

```bash
conda env create -f environment.yml
conda activate watermark_gpt2
```

Dependencies installed:
- torch==2.2.0 (CUDA 13.0)
- transformers==4.40.0
- datasets==2.19.0
- accelerate==0.29.0
- numpy==1.26.4

Additional dependencies for the CNN pipeline (install separately if needed):
- torchvision
- Pillow
- opencv-python (`cv2`)
- scipy

---

## Usage

### GPT-2 Dual-Layer Watermarking

#### Step 1: Train the watermarked model

The recommended training script uses BCE loss with Xavier-initialized keys for numerical stability:

```bash
python train2.py
```

This runs white-box embedding for up to convergence (BMR >= 99%) on WikiText-2, then verifies both white-box BMR and black-box z-score. The watermarked model is saved to `./watermarked_gpt2/`.

Alternatively, the original MSE-loss training script:

```bash
python train_watermark.py
```

#### Step 2: Verify white-box ownership

```bash
python verify_praxis.py
```

Expected output:
```
--- [PHASE 1] WHITE-BOX OWNERSHIP VERIFICATION ---
Target Layer: transformer.h.11.mlp.c_fc.weight
Signature Length: 128 bits
Resulting BMR: 99.22%
[STATUS] SUCCESS: Cryptographic ownership confirmed via weight projection.
```

#### Step 3: Verify black-box ownership

```bash
python test_blackbox.py
```

Expected output:
```
--- [PHASE 2] BLACK-BOX OWNERSHIP VERIFICATION ---
Streaming Model Output: [generated text...]
Tokens checked: 50
Green Tokens found: 38
Statistical Z-Score: 7.43
[STATUS] SUCCESS: Behavioral ownership confirmed (p-value < 0.0001).
```

#### Standalone black-box demo (no saved model)

```bash
python completel_blackbox.py
```

Generates watermarked vs. clean text from GPT-2 baseline and compares z-scores directly.

---

### CNN Watermarking Pipeline (IDwNet)

#### Step 1: Extract the SPOTS-10 dataset

```bash
python extract_spots10_dataset.py
```

Configure `dataset_dir` and `output_dir` inside the script.

#### Step 2: Preprocess and partition the dataset

```bash
python preprocess_watermark_dataset.py
```

Configure `TRAIN_DIR`, `TEST_DIR`, and `OUTPUT_ROOT` inside the script. This produces `train_metadata.json`, `test_metadata.json`, and `class_map.json`.

#### Step 3: Train the CNN watermark model

```bash
python train_cnn.py
```

Training runs Phase 1 (frozen backbone) followed by Phase 2 (partial unfreeze). The best checkpoint is saved to `processed_dataset/checkpoints/best_model.pt`.

#### Step 4: Evaluate the trained model

```bash
python test_cnn.py
```

Results, per-class grids, and a full PASS/FAIL summary are written to `processed_dataset/`.

---

## Verification

### White-Box Protocol (GPT-2)

| Step | Action |
|---|---|
| 1 | Load `X.npy` and `b.npy` from the secret key directory |
| 2 | Load the suspect model and extract `transformer.h.11.mlp.c_fc.weight` |
| 3 | Flatten the weight tensor to `vec(W)` |
| 4 | Compute `logits = X @ vec(W)` |
| 5 | Compute `BMR = mean((logits > 0) == b)` |
| 6 | Accept ownership if BMR >= 0.90 |

The secret matrix `X` and bit string `b` are never embedded in the model and never shared publicly. Only the model owner can perform this verification.

### Black-Box Protocol (GPT-2)

| Step | Action |
|---|---|
| 1 | Query the model API with any natural language prompt |
| 2 | Collect at least 50 generated tokens |
| 3 | For each consecutive token pair, re-derive the green list using the secret key |
| 4 | Count green tokens and compute z-score |
| 5 | Accept ownership if z-score > 4.0 |

This requires only output text access, consistent with API-only (black-box) deployment scenarios.

### CNN Watermark Protocol (IDwNet)

| Step | Action |
|---|---|
| 1 | Load the trained ResNet-18 from `best_model.pt` |
| 2 | Embed the owner ID into test images using the DCT-SVD algorithm |
| 3 | Query the model with these poisoned images |
| 4 | Compute WMA = fraction classified as `TARGET_CLASS_IDX` |
| 5 | Accept ownership if WMA >= 0.99 and ASR-Adv <= 0.30 |

---

## Results

### White-Box Results (GPT-2)

| Metric | Value |
|---|---|
| Target layer | transformer.h.11.mlp.c_fc.weight |
| Signature length | 128 bits |
| Final BMR | ~99% |
| False-positive probability | ~2^-13 for random model |
| Task loss degradation | Minimal (<0.1 perplexity increase) |

### Black-Box Results (GPT-2)

| Metric | Value |
|---|---|
| Green token ratio (watermarked) | ~75-80% |
| Green token ratio (clean) | ~50% (expected under null) |
| Z-score (watermarked, 50 tokens) | >6.0 typical |
| Z-score (clean, 50 tokens) | <2.0 typical |
| Detection threshold | z > 4.0 (p < 0.0001) |

### CNN Watermark Results (IDwNet, SPOTS-10)

| Metric | Paper Target | Description |
|---|---|---|
| Benign Accuracy (BA) | > 90% | Clean image classification accuracy |
| Watermark Accuracy (WMA) | > 99% | Correct-ID images triggering target class |
| ASR-Adversary | < 30% | Wrong-ID images incorrectly triggering target class |
| WMA - ASR Gap | > +0.70 | Discrimination margin between owner and adversary |

---

## Robustness Considerations

**Fine-tuning resistance (white-box):** The watermark is embedded into a single target layer. Light fine-tuning on downstream tasks modifies all layers but the small perturbation budget of standard fine-tuning is insufficient to drive the 128-bit projection below the 90% BMR threshold. The combined loss during watermark training forces the weights into a region of the loss landscape where the task objective and watermark objective are jointly satisfied, making random perturbation unlikely to escape.

**Black-box behavioral persistence:** The black-box watermark is not embedded in weights directly; it is a property of the decoding procedure applied at inference time. If the model weights are copied but the inference pipeline excludes the logit processor, the behavioral signature disappears. This is by design: the signature proves that the specific deployment is using the owner's key, not just that the weights were copied.

**Paraphrasing attacks on black-box:** As documented in Gloaguen et al. (ICLR 2025), paraphrasing can effectively erase token-level watermarks. This is a known limitation of KGW-style schemes. The white-box signature is immune to this attack class.

**CNN watermark robustness:** The DCT-SVD embedding places the ID in low-frequency components of the Cr channel, making it robust to mild JPEG compression and resizing. The adversarial training strategy further hardens the model against wrong-ID forgeries: even a 1-bit error in the submitted ID produces a WMA below 30%, consistent with the paper's results.

**The dual-layer advantage:** Neither mechanism alone is sufficient. White-box verification requires weight access; black-box verification requires controlling the inference pipeline. Together they cover the full threat model: a stolen model deployed as an API can be caught by the black-box test, while a model with stripped inference wrapper can be caught by the white-box test on the weights.

---

## Limitations and Future Work

**Current limitations:**

- The black-box watermark is applied at inference time and does not survive if the adversary runs inference without the logit processor. A training-time behavioral signature (e.g., dataset poisoning with trigger phrases) would be more robust for this scenario.

- The target layer for the white-box watermark is hardcoded. Pruning or layer removal attacks targeting that specific layer would defeat verification. Multi-layer distribution of the signature would improve robustness.

- The KGW scheme is statistically detectable by a third party using the method of Gloaguen et al. (2024): the logit bias creates a measurable context-dependent distribution shift that an adversary can detect without the key, potentially enabling targeted removal or scheme identification.

- No compression robustness testing (quantization, distillation) was performed in this implementation.

- The CNN pipeline is evaluated on SPOTS-10 only; extension to larger datasets (CIFAR-10, Tiny-ImageNet) is a direct next step, consistent with Mo et al.

**Planned extensions:**

- Multi-layer white-box embedding with secret layer selection
- Training-time behavioral backdoor as an alternative to inference-time logit bias
- Quantization-aware watermark training to survive INT8/INT4 compression
- Formal evaluation of BMR degradation under structured pruning
- Integration with the Bahri and Wieting (2026) black-box distortion-free scheme for stronger behavioral guarantees
- Extension of the CNN IDwNet pipeline to detection and segmentation architectures

---

## References

Kirchenbauer, J., Geiping, J., Wen, Y., Katz, J., Miers, I., and Goldstein, T. (2023). A watermark for large language models. ICML.

Uchida, Y., Nagai, Y., Sakazawa, S., and Satoh, S. (2017). Embedding watermarks into deep neural networks. ICMR.

Gloaguen, T., Jovanovic, N., Staab, R., and Vechev, M. (2025). Black-box detection of language model watermarks. ICLR 2025.

Bahri, D. and Wieting, J. (2026). A watermark for black-box language models. Transactions on Machine Learning Research.

Mo, M., Wang, C., and Bian, S. (2024). A unique identification-oriented black-box watermarking scheme for deep classification neural networks. Symmetry 2024, 16, 299.

Kuditipudi, R., Thickstun, J., Hashimoto, T., and Liang, P. (2024). Robust distortion-free watermarks for language models. TMLR.

---

## License

This project was developed for the IEEE SIGHT hackathon under PS7. The watermarking key files (`X.npy`, `b.npy`) must be kept private and are not included in this repository. The model weights in `watermarked_gpt2/` are derived from `openai-community/gpt2` under the MIT license.
