"""Inspect a saved VPD decomposition: report sparsity and reconstruction fidelity.

Loads ``decomposition.pt`` (written by ``scripts/decompose.py``), rebuilds the
``ComponentLinear`` wrappers and the CI (causal-importance) transformer, runs a
batch of real expressions through the target model, and reports:

  - per-module faithfulness (max abs weight-reconstruction error of ``V @ U`` vs
    the original weight),
  - per-module CI L0 (mean number of subcomponents active per token), the key
    sparsity signal: low L0 means each token's computation routes through few
    subcomponents.

Example:
    python scripts/inspect_decomposition.py \\
        --decomposition checkpoints/reversed-5digit/vpd/decomposition.pt \\
        --checkpoint checkpoints/reversed-5digit/ --data-dir data
"""

import argparse
from pathlib import Path
from typing import Any, cast

import torch

from scripts.decompose import make_loader
from src.config import resolve_checkpoint
from src.utils import get_device, load_model
from src.vpd.nano import (
    CITransformer,
    Config,
    clear_wrapper_masks,
    install_components,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect a saved VPD decomposition")
    parser.add_argument("--decomposition", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=123)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device("auto")

    payload: dict[str, Any] = torch.load(
        args.decomposition, map_location="cpu", weights_only=False
    )
    c_per_module: dict[str, int] = payload["C_per_module"]
    ci_cfg: dict[str, Any] = payload["ci_cfg"]
    seq_len = int(ci_cfg["seq_len"])

    checkpoint_path, config_path = resolve_checkpoint(args.checkpoint, args.config)
    model = load_model(checkpoint_path, config_path)
    model.to(device)
    model.eval()

    wrappers = install_components(model, c_per_module)
    for name, w in wrappers.items():
        saved = payload["wrappers"][name]
        w.V.data = saved["V"].to(device)
        w.U.data = saved["U"].to(device)

    d_in_per_module = {
        name: int(payload["wrappers"][name]["W_target"].shape[1]) for name in wrappers
    }
    cfg = Config(
        C_per_module=c_per_module,
        seq_len=seq_len,
        ci_d_model=int(ci_cfg["ci_d_model"]),
        ci_n_blocks=int(ci_cfg["ci_n_blocks"]),
        ci_n_heads=int(ci_cfg["ci_n_heads"]),
        ci_mlp_hidden=int(ci_cfg["ci_mlp_hidden"]),
        ci_rope_base=float(ci_cfg["ci_rope_base"]),
        leaky_alpha=float(ci_cfg["leaky_alpha"]),
    )
    ci_fn = CITransformer(d_in_per_module, c_per_module, cfg)
    ci_fn.load_state_dict({k: v for k, v in payload["ci_fn"].items()})
    ci_fn.to(device)
    ci_fn.eval()

    loader = make_loader(
        args.data_dir / "val.jsonl", args.batch_size, seq_len, args.seed
    )
    input_ids = next(loader).to(device)

    clear_wrapper_masks(wrappers)
    with torch.no_grad():
        _ = model(input_ids)
        acts = {name: cast(torch.Tensor, w.last_input) for name, w in wrappers.items()}
        ci_lower, _ci_upper, _pre = ci_fn(acts)

    print(f"{'module':24s} {'C':>5s} {'max|W-VU|':>11s} {'mean L0':>9s}")
    total_l0 = 0.0
    for name in sorted(wrappers):
        w = wrappers[name]
        err = (w.weight_delta().abs().max()).item()
        l0 = (ci_lower[name] > cfg.ci_alive_threshold).float().sum(-1).mean().item()
        total_l0 += l0
        print(f"{name:24s} {c_per_module[name]:5d} {err:11.2e} {l0:9.2f}")
    print(
        f"\nTotal mean L0 across {len(wrappers)} modules: {total_l0:.1f} "
        f"(of {sum(c_per_module.values())} subcomponents)"
    )


if __name__ == "__main__":
    main()
