# PixelBot — QLoRA Fine-Tuning on `Qwen/Qwen2.5-0.5B-Instruct`

A Google Colab notebook that fine-tunes **`Qwen/Qwen2.5-0.5B-Instruct`** using **4-bit QLoRA** (`peft` + `bitsandbytes` + `trl`) to act as **PixelBot**, a customer support assistant for **Pixel & Byte Computers**.

## Overview

The workflow in the notebook covers:
1. **Environment & Hardware Check**: Installs/upgrades `transformers`, `peft`, `trl`, `accelerate`, `bitsandbytes`, and `datasets`, checks library versions and `masking_utils.create_causal_mask`, and detects the CUDA GPU (tested on an NVIDIA **Tesla T4**, compute capability `7.5`, ~14.6 GB VRAM).
2. **Tokenizer Setup**: Loads `Qwen/Qwen2.5-0.5B-Instruct` tokenizer (`pad_token` set to `eos_token` if unset, `padding_side = "right"`).
3. **Dataset Preparation**: Builds a 40-example Q&A dataset covering store info, payments/policies, repairs, and products/services, formatted into chat messages (`system`, `user`, `assistant`) using `tokenizer.apply_chat_template`.
4. **Evaluation Prompts**: Defines 11 test questions across three categories:
   - `SEEN` (2 questions)
   - `UNSEEN` (7 reworded/combined questions answerable from the store facts)
   - `OUT-OF-SCOPE` (2 questions outside the training data)
5. **4-Bit QLoRA Model & LoRA Config**: Loads `Qwen/Qwen2.5-0.5B-Instruct` with `BitsAndBytesConfig` (`load_in_4bit=True`, `nf4`, double quantization, `float16` compute dtype on T4 / `bfloat16` on SM $\ge$ 8.0) and attaches a `LoraConfig` (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`) across `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, and `down_proj`.
6. **Baseline Evaluation**: Runs greedy generation (`do_sample=False`, `max_new_tokens=60`) on the base model before fine-tuning and prints the original answers.
7. **Supervised Fine-Tuning (In Progress)**: Starts setting up `SFTTrainer` and `SFTConfig` (includes a T4/SM<8 compatibility guard for `trl.kernels.chunked_logprob._MM_OUT_DTYPE`), ending at `training_args =`.

## Requirements

- **Runtime**: Python 3 with a CUDA-enabled GPU recommended (the notebook uses a Tesla T4 GPU).
- **Python Packages**:
  - `transformers`
  - `peft`
  - `trl`
  - `accelerate`
  - `bitsandbytes`
  - `datasets`
  - `torch`
  - `pandas`

## Usage

1. Open the notebook in **Google Colab** and select a **GPU** runtime (e.g., T4).
2. Run the setup and version-check cells to install dependencies and verify GPU availability.
3. Run the tokenizer, dataset (`40` Q&A pairs), and `test_questions` cells.
4. Load the quantized base model and LoRA configuration, then run the baseline `ask()` evaluation cell to capture pre-tuning responses.
5. Complete the final cell (`training_args` and `SFTTrainer` initialization/training), then re-run `ask()` on `test_questions` to compare post-fine-tuning responses against the baseline.

## Notes & Known Warnings

- **Incomplete Final Cell**: The last code cell stops at `training_args =` and does not yet instantiate `SFTConfig` / `SFTTrainer` or call `.train()`.
- **Dependency Conflict Notice**: Installing/upgrading packages in Colab may log a `pip` dependency resolver note (for example, `cudf-cu13` vs. `pyarrow`).
- **`torch_dtype` Deprecation**: `AutoModelForCausalLM.from_pretrained` logs a `transformers` warning that `torch_dtype` is deprecated in favor of `dtype`.
- **Hugging Face Hub Rate Limits**: Downloading from Hugging Face without `HF_TOKEN` prints an unauthenticated-request warning.