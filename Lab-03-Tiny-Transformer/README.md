# TinyStories Character-Level Decoder Transformer

A PyTorch implementation of a decoder-only Transformer (`TinyTransformer`) trained from scratch on a subset of the **TinyStories** (`roneneldan/TinyStories`) dataset using a character-level tokenizer[cite: 10]. The notebook includes baseline training on a T4 GPU, text generation with temperature and top-$k$ sampling, and ablation experiments across model depth, attention heads, and training epochs[cite: 10].

## Overview

* **Dataset:** `roneneldan/TinyStories` streamed via Hugging Face `datasets` (`10,000` training stories and `1,000` validation stories), separated using `\x03` as a story delimiter[cite: 10]
* **Tokenization:** Character-level vocabulary (`95` unique tokens; ~`8.68M` training tokens and ~`792k` validation tokens)[cite: 10]
* **Architecture:** Pre-LayerNorm decoder-only Transformer with causal multi-head self-attention, $4\times$ GELU feed-forward blocks, learned positional embeddings, and weight tying between token embeddings and the output projection head[cite: 10]
* **Training & Decoding:** AdamW optimizer with linear warmup and cosine learning-rate decay, mixed precision (`torch.amp.autocast('cuda', dtype=torch.float16)`) with `GradScaler`, and sampling via temperature scaling + top-$k$ filtering[cite: 10]

## Default Configuration

| Parameter | Value | Description |
| :--- | :--- | :--- |
| `d_model` | `128` | Model / embedding dimension |
| `n_heads` | `4` | Number of attention heads (`head_dim = 32`) |
| `n_layers` | `4` | Number of Transformer blocks |
| `block_size` | `128` | Maximum context window length |
| `batch_size` | `64` | Batch size for training and evaluation |
| `epochs` | `10` | Training epochs (`200` steps/epoch; `2,000` total steps) |
| `lr` | `3e-4` | Peak learning rate (`warmup_steps = 100`, `min_lr = 3e-5`) |
| `dropout` | `0.1` | Dropout probability |

## Results

### 10-Epoch Baseline (`4` layers, `4` heads, ~`0.82M` parameters)
* **Initial validation loss:** ~`2.00`[cite: 10]
* **Final validation loss:** ~`0.98` (`0.9736` in the 10-epoch experiment run)[cite: 10]
* **Final validation perplexity:** ~`2.65` (down from ~`95` at random guessing over 95 character tokens)[cite: 10]

### Ablation Experiments

#### Epoch Comparison (`4` layers, `4` heads)
| Epochs | Steps | Val Loss | Val Perplexity |
| :--- | :--- | :--- | :--- |
| `2` | `400` | `1.6184` | `5.04` |
| `5` | `1,000` | `1.1296` | `3.10` |
| `10` | `2,000` | `0.9736` | `2.65`[cite: 10]

#### Architecture Comparison (`5` epochs / `1,000` steps)
| Layers | Heads | Head Dim | Val Loss | Val Perplexity |
| :--- | :--- | :--- | :--- | :--- |
| `1` | `2` | `64` | `1.3115` | `3.71` |
| `2` | `4` | `32` | `1.2056` | `3.34` |
| `4` | `4` | `32` | `1.1296` | `3.10` |
| `4` | `8` | `16` | `1.1679` | `3.22`[cite: 10]

## Key Observations

* Increasing network depth from `1` to `2` to `4` layers steadily reduces validation loss at 5 epochs, whereas splitting `d_model = 128` across `8` heads instead of `4` slightly degrades validation loss (`1.1679` vs. `1.1296`)[cite: 10].
* Character-level modeling on a compact ~`0.82M`-parameter network learns basic story structure, punctuation, and common words, while occasionally producing spelling slips or non-ASCII artifacts (`â€`) inherited from raw text[cite: 10].

## Setup & Usage

1. Open the notebook in Google Colab (preferably with a GPU runtime such as a T4) or a local Jupyter environment with PyTorch and Hugging Face `datasets` installed[cite: 10].
2. Run the cells in order to:
   * Stream and tokenize the `roneneldan/TinyStories` dataset[cite: 10]
   * Train the baseline `TinyTransformer` model and generate sample stories[cite: 10]
   * Run the epoch and architecture ablation experiments[cite: 10]

> **Note:** The final cell in the shared notebook was truncated mid-code, so make sure to complete or verify any trailing cells before executing the full script end-to-end[cite: 10].