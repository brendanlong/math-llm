"""Rebuild a saved VPD decomposition (component wrappers + CI function).

``scripts/decompose.py`` writes ``decomposition.pt`` containing each module's
component basis (V/U), the original weights, and the CI (causal-importance)
transformer state. This helper reloads all of it onto a target model so
downstream scripts (inspection, causal validation) can run the decomposed model.
"""

from pathlib import Path
from typing import Any, NamedTuple, Optional

import torch

from src.config import resolve_checkpoint
from src.model import Model
from src.utils import load_model
from src.vpd.nano import (
    CITransformer,
    ComponentLinear,
    Config,
    install_components,
)


class LoadedDecomposition(NamedTuple):
    """A target model with VPD component wrappers installed, plus the CI function."""

    model: Model
    wrappers: dict[str, ComponentLinear]
    ci_fn: CITransformer
    cfg: Config
    payload: dict[str, Any]


def load_decomposition(
    decomposition_path: Path,
    checkpoint: Path,
    device: torch.device,
    config: Optional[Path] = None,
) -> LoadedDecomposition:
    """Load a saved decomposition onto its target model.

    Args:
        decomposition_path: Path to ``decomposition.pt``.
        checkpoint: Path to the target checkpoint (file or directory).
        device: Device to place the model and CI function on.
        config: Optional explicit model config (auto-detected otherwise).

    Returns:
        A ``LoadedDecomposition`` with the model (component wrappers installed),
        the wrappers dict, the loaded CI transformer, the reconstructed ``Config``,
        and the raw payload.
    """
    payload: dict[str, Any] = torch.load(
        decomposition_path, map_location="cpu", weights_only=False
    )
    c_per_module: dict[str, int] = payload["C_per_module"]
    ci_cfg: dict[str, Any] = payload["ci_cfg"]

    checkpoint_path, config_path = resolve_checkpoint(checkpoint, config)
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
        seq_len=int(ci_cfg["seq_len"]),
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

    return LoadedDecomposition(model, wrappers, ci_fn, cfg, payload)
