"""Train the small GPT from random initialization."""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import torch

from model import ByteTokenizer, GPTConfig, GPTLanguageModel


def choose_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_batch(
    split: torch.Tensor, batch_size: int, block_size: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    if len(split) <= block_size:
        raise ValueError(
            f"Need more than {block_size} bytes in each data split; "
            "use a smaller --block-size or provide more text."
        )
    starts = torch.randint(len(split) - block_size, (batch_size,))
    x = torch.stack([split[i : i + block_size] for i in starts])
    y = torch.stack([split[i + 1 : i + block_size + 1] for i in starts])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(
    model: GPTLanguageModel,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    batch_size: int,
    block_size: int,
    device: torch.device,
    eval_iters: int,
) -> dict[str, float]:
    model.eval()
    result = {}
    for name, data in (("train", train_data), ("val", val_data)):
        losses = []
        for _ in range(eval_iters):
            x, y = get_batch(data, batch_size, block_size, device)
            _, loss = model(x, y)
            losses.append(loss.item())
        result[name] = sum(losses) / len(losses)
    model.train()
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="UTF-8 training text")
    parser.add_argument("--out", type=Path, default=Path("checkpoints/model.pt"))
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or mps")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--n-embd", type=int, default=128)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--n-layer", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max-iters", type=int, default=5000)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--eval-iters", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = choose_device(args.device)

    if not args.data.is_file():
        raise SystemExit(f"Dataset not found: {args.data}")
    raw_text = args.data.read_text(encoding="utf-8")
    encoded = torch.tensor(ByteTokenizer.encode(raw_text), dtype=torch.long)
    if len(encoded) < 4:
        raise SystemExit("Dataset is too small; provide at least a few bytes of text.")

    split_at = max(1, int(0.9 * len(encoded)))
    train_data, val_data = encoded[:split_at], encoded[split_at:]
    config = GPTConfig(
        block_size=args.block_size,
        n_embd=args.n_embd,
        n_head=args.n_head,
        n_layer=args.n_layer,
        dropout=args.dropout,
    )
    # A tiny corpus cannot support the requested context in both splits.
    if min(len(train_data), len(val_data)) <= config.block_size:
        raise SystemExit(
            f"Both train and validation splits must contain more than "
            f"{config.block_size} bytes. Add more text or lower --block-size."
        )

    model = GPTLanguageModel(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    parameter_count = sum(p.numel() for p in model.parameters())
    print(f"device={device} parameters={parameter_count:,} bytes={len(encoded):,}")

    best_val = math.inf
    for step in range(args.max_iters + 1):
        if step % args.eval_interval == 0 or step == args.max_iters:
            losses = estimate_loss(
                model, train_data, val_data, args.batch_size, config.block_size,
                device, args.eval_iters
            )
            print(
                f"step {step:>6} | train {losses['train']:.4f} "
                f"| val {losses['val']:.4f}"
            )
            if losses["val"] < best_val:
                best_val = losses["val"]
                args.out.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "config": config.to_dict(),
                        "step": step,
                        "val_loss": best_val,
                    },
                    args.out,
                )
        if step == args.max_iters:
            break
        x, y = get_batch(train_data, args.batch_size, config.block_size, device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    print(f"best checkpoint: {args.out} (validation loss {best_val:.4f})")


if __name__ == "__main__":
    main()
