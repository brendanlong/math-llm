"""Run adVersarial Parameter Decomposition (VPD) on a trained arithmetic model.

Wires the vendored single-file VPD core (``src/vpd/nano.py``, from
goodfire-ai/param-decomp) to this repo's ``ArithmeticModel``. The standard
transformer's attention (q/k/v/out) and MLP (feed_forward.0/.2) ``nn.Linear``
weights are each decomposed into a sum of sparsely-used, low-rank
subcomponents; the token/position embeddings, the unembedding (``lm_head``),
and all LayerNorms are left intact, per the VPD method.

The decomposition target must produce logits from ``model(input_ids)``, which
``ArithmeticModel`` does when called without labels. We feed it fixed-length
batches of tokenized arithmetic expressions.

Example:
    python scripts/decompose.py \\
        --checkpoint checkpoints/reversed-5digit/ \\
        --data-dir data --n-steps 8000

The vendored core logs convergence metrics to the console (or W&B with
``--wandb``): the key signals are ``loss/faith`` (weight reconstruction) and
``loss/stoch`` / ``loss/ppgd`` (behavioral reconstruction under sampled and
adversarial subcomponent masks) falling, while the importance loss drives the
per-module CI L0 (number of active subcomponents per token) down.
"""

import argparse
import json
from collections.abc import Iterator
from pathlib import Path

import torch
import torch.nn as nn
from torch import Tensor

from src.config import resolve_checkpoint
from src.tokenizer import END_TOKEN_ID, tokenizer
from src.utils import get_device, load_model, setup_logging
from src.vpd.nano import Config, decompose


def build_c_per_module(model: nn.Module, multiplier: float) -> dict[str, int]:
    """Map each decomposable ``nn.Linear`` path to its subcomponent count.

    Decomposes every ``nn.Linear`` under a transformer layer (attention q/k/v/out
    projections and the two MLP projections), skipping the unembedding
    ``lm_head`` and the embeddings (which VPD does not decompose). The component
    count defaults to ``max(d_in, d_out)`` so the low-rank basis ``V @ U`` can
    reconstruct a full-rank weight exactly; ``multiplier`` scales this slack.

    Args:
        model: The target model to inspect.
        multiplier: Scales the per-module component count.

    Returns:
        Mapping from submodule path to component count.
    """
    c_per_module: dict[str, int] = {}
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if not name.startswith("layers."):
            continue
        d_out, d_in = module.weight.shape
        c_per_module[name] = max(1, int(round(max(d_in, d_out) * multiplier)))
    if not c_per_module:
        raise ValueError("No decomposable nn.Linear modules found under 'layers.'")
    return c_per_module


def encode_padded(expression: str, seq_len: int) -> list[int]:
    """Tokenize one expression and pad/truncate to ``seq_len`` with end tokens."""
    tokens = tokenizer.encode(expression)[:seq_len]
    tokens.extend([END_TOKEN_ID] * (seq_len - len(tokens)))
    return tokens


def make_loader(
    data_path: Path, batch_size: int, seq_len: int, seed: int
) -> Iterator[Tensor]:
    """Infinite iterator of ``[batch_size, seq_len]`` int64 token-id batches.

    Reads every expression from ``data_path`` once into memory, then yields
    shuffled fixed-length batches forever (reshuffling each pass), matching the
    interface the VPD core expects.

    Args:
        data_path: JSONL file with one expression per line.
        batch_size: Examples per yielded batch.
        seq_len: Fixed sequence length (pad/truncate target).
        seed: Seed for the shuffling generator.

    Yields:
        ``[batch_size, seq_len]`` int64 CPU tensors.
    """
    with open(data_path, "r") as f:
        encoded = [
            encode_padded(line.rstrip("\n"), seq_len) for line in f if line.strip()
        ]
    data = torch.tensor(encoded, dtype=torch.long)
    generator = torch.Generator().manual_seed(seed)
    n = data.shape[0]
    while True:
        order = torch.randperm(n, generator=generator)
        for start in range(0, n - batch_size + 1, batch_size):
            yield data[order[start : start + batch_size]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run VPD parameter decomposition on a trained arithmetic model"
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to a checkpoint file or directory containing one",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to model_config.yaml (auto-detected from checkpoint dir if omitted)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Directory containing train.jsonl and val.jsonl",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=24,
        help="Fixed sequence length to pad/truncate expressions to",
    )
    parser.add_argument("--n-steps", type=int, default=8000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument(
        "--components-multiplier",
        type=float,
        default=1.0,
        help="Scale per-module subcomponent count (default max(d_in, d_out))",
    )
    parser.add_argument("--main-lr", type=float, default=3e-4)
    parser.add_argument(
        "--coeff-imp",
        type=float,
        default=1e-3,
        help="Importance-minimality (sparsity) loss coefficient",
    )
    parser.add_argument(
        "--faithfulness-warmup-steps",
        type=int,
        default=400,
        help="Steps of weight-only faithfulness warmup before the main loop",
    )
    # Scaled-down CI ('causal importance') transformer for this toy model.
    parser.add_argument("--ci-d-model", type=int, default=256)
    parser.add_argument("--ci-n-blocks", type=int, default=4)
    parser.add_argument("--ci-n-heads", type=int, default=4)
    parser.add_argument("--ci-mlp-hidden", type=int, default=512)
    parser.add_argument("--eval-freq", type=int, default=500)
    parser.add_argument("--slow-eval-freq", type=int, default=2000)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--wandb", action="store_true", help="Log to Weights & Biases")
    parser.add_argument("--wandb-run-name", type=str, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to write the resolved decomposition config (default: <checkpoint dir>/vpd)",
    )
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()

    checkpoint_path, config_path = resolve_checkpoint(args.checkpoint, args.config)
    device = get_device("auto")
    model = load_model(checkpoint_path, config_path)
    model.to(device)
    model.eval()

    c_per_module = build_c_per_module(model, args.components_multiplier)
    total_components = sum(c_per_module.values())
    print(
        f"Decomposing {len(c_per_module)} modules, "
        f"{total_components} total subcomponents",
        flush=True,
    )

    output_dir = args.output_dir or (checkpoint_path.parent / "vpd")
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "decompose_config.json", "w") as f:
        json.dump(
            {
                "checkpoint": str(checkpoint_path),
                "config": str(config_path),
                "c_per_module": c_per_module,
                "args": {k: str(v) for k, v in vars(args).items()},
            },
            f,
            indent=2,
        )

    cfg = Config(
        C_per_module=c_per_module,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        seq_len=args.seq_len,
        seed=args.seed,
        main_lr=args.main_lr,
        coeff_imp=args.coeff_imp,
        faithfulness_warmup_steps=args.faithfulness_warmup_steps,
        ci_d_model=args.ci_d_model,
        ci_n_blocks=args.ci_n_blocks,
        ci_n_heads=args.ci_n_heads,
        ci_mlp_hidden=args.ci_mlp_hidden,
        eval_freq=args.eval_freq,
        slow_eval_freq=args.slow_eval_freq,
        log_every=args.log_every,
        use_wandb=args.wandb,
        wandb_run_name=args.wandb_run_name,
    )

    train_loader = make_loader(
        args.data_dir / "train.jsonl", cfg.batch_size, cfg.seq_len, cfg.seed
    )
    eval_loader = make_loader(
        args.data_dir / "val.jsonl", cfg.eval_batch_size, cfg.seq_len, cfg.seed + 1
    )

    decompose(model, cfg, train_loader, eval_loader, save_dir=str(output_dir))
    print(f"Decomposition saved to {output_dir / 'decomposition.pt'}", flush=True)


if __name__ == "__main__":
    main()
