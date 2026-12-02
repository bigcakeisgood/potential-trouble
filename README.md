# Potential Trouble — a GPT built from scratch

A small, readable, decoder-only Transformer language model implemented from random initialization. It does **not** load pretrained weights or call a hosted LLM.

The first version is intentionally educational and modest: a byte-level tokenizer, causal self-attention, Transformer blocks, a training loop, checkpoints, and autoregressive text generation. PyTorch is used for tensors and automatic differentiation; the model architecture and training pipeline live in this repository.

> This is a learning project, not a ChatGPT-sized model. Its quality depends on the text you train it on, the amount of compute available, and training time.

## Requirements

- Python 3.10+
- PyTorch 2.1+
- [uv](https://docs.astral.sh/uv/) for the CPU-only installation below

The requirements file points to the official PyTorch CPU wheel index. Use uv's explicit CPU backend option so it does not select CUDA/NVIDIA builds:

```bash
uv pip install --torch-backend=cpu -r requirements.txt
```

If you use a project-managed Python environment, run that command with the environment's Python selected. The `--torch-backend=cpu` option is important; the index setting alone is not the explicit backend selector.

## Prepare data

Put a plain UTF-8 text corpus in a file, for example `data.txt`. Start with a small, clean corpus you have permission to use. The model learns to continue text; it does not automatically become a helpful chat assistant just because it is a Transformer.

## Train from random weights

```bash
python train.py --data data.txt --out checkpoints/model.pt
```

Useful options:

```bash
python train.py --help
python train.py --data data.txt --max-iters 2000 --batch-size 16 --block-size 128
```

The script automatically selects CUDA, then Apple MPS, then CPU. Smaller batch sizes, context lengths, embedding dimensions, and layer counts use less memory. Training on CPU is supported but can be slow.

## Generate text

```bash
python generate.py --checkpoint checkpoints/model.pt --prompt "Once upon a time"
```

## Project layout

- `model.py` — byte tokenizer, causal self-attention, Transformer, sampling
- `train.py` — data loading, training, validation, checkpoint saving
- `generate.py` — load a checkpoint and generate text
- `tests/test_model.py` — small shape and tokenizer tests

## What “from scratch” means here

- All model parameters start randomly initialized.
- No pretrained model, tokenizer, or model hub is used.
- The tokenizer maps UTF-8 bytes directly to IDs 0–255.
- Attention and Transformer blocks are implemented in this project.
- PyTorch supplies tensor math, GPU support, and gradients.

Next milestones could include a learned/subword tokenizer, larger datasets, mixed precision, training logs, instruction fine-tuning, and a chat template. Those should be added only after the small model trains and generates reliably.
