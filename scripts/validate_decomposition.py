"""Causally validate VPD subcomponents against the known addition algorithm.

The decomposition is only interesting if its subcomponents map onto real pieces
of the model's algorithm. Because this model's algorithm is known, we can test
that causally instead of by storytelling. Two experiments, both symmetric:

  1. **Carry test.** Split problems into carrying (some column sum >= 10) and
     non-carrying. Rank every subcomponent by how much ablating it *alone* hurts
     carrying relative to non-carrying (a causal selectivity score), then ablate
     the top-K together and confirm carrying accuracy collapses while
     non-carrying survives. Control: ablating K random live components does not
     selectively break carrying.
  2. **Place-value test.** Same procedure with ragged-length vs aligned-length
     operands, to probe the digit-alignment / right-justification routing.

Ablating a subcomponent means zeroing its mask entry while keeping the exact
target weight via the delta path, so the forward returns ``target_output minus
that component's contribution``.

Example:
    python scripts/validate_decomposition.py \\
        --decomposition checkpoints/reversed-5digit/vpd/decomposition.pt \\
        --checkpoint checkpoints/reversed-5digit/
"""

import argparse
import random
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor

from src.tokenizer import BEGIN_TOKEN_ID, END_TOKEN_ID, EQUALS_TOKEN_ID, tokenizer
from src.utils import get_device
from src.vpd.load import load_decomposition
from src.vpd.nano import ComponentLinear, clear_wrapper_masks

Component = tuple[str, int]


def has_carry(a: int, b: int) -> bool:
    """True if school-book addition of a + b produces a carry at any column."""
    carry = 0
    while a > 0 or b > 0:
        if (a % 10) + (b % 10) + carry >= 10:
            return True
        carry = 1 if (a % 10) + (b % 10) + carry >= 10 else 0
        a //= 10
        b //= 10
    return False


def reversed_example(a: int, b: int) -> str:
    """Format a 2-operand problem exactly as the reversed-format training data."""
    return f"<begin>{str(a)[::-1]}+{str(b)[::-1]}={str(a + b)[::-1]}<end>"


def sample_problems(
    rng: random.Random,
    n: int,
    digits_a: tuple[int, int],
    digits_b: tuple[int, int],
    want_carry: Optional[bool] = None,
) -> list[tuple[int, int]]:
    """Sample n distinct (a, b) pairs with given digit-count ranges and carry status."""
    out: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    while len(out) < n:
        da = rng.randint(*digits_a)
        db = rng.randint(*digits_b)
        a = rng.randint(10 ** (da - 1), 10**da - 1) if da > 1 else rng.randint(0, 9)
        b = rng.randint(10 ** (db - 1), 10**db - 1) if db > 1 else rng.randint(0, 9)
        if (a, b) in seen:
            continue
        if want_carry is not None and has_carry(a, b) != want_carry:
            continue
        seen.add((a, b))
        out.append((a, b))
    return out


def build_batch(
    problems: list[tuple[int, int]], seq_len: int, device: torch.device
) -> tuple[Tensor, Tensor]:
    """Tokenize problems into (input_ids, labels) with labels masked to answer digits.

    Labels are -100 everywhere except the result-digit positions and the final
    ``<end>`` token (everything up to and including ``=`` is masked, as is padding),
    matching the training label scheme.
    """
    ids_rows: list[list[int]] = []
    for a, b in problems:
        toks = tokenizer.encode(reversed_example(a, b))[:seq_len]
        toks.extend([END_TOKEN_ID] * (seq_len - len(toks)))
        ids_rows.append(toks)
    input_ids = torch.tensor(ids_rows, dtype=torch.long, device=device)

    labels = input_ids.clone()
    for i in range(labels.shape[0]):
        row = input_ids[i]
        eq = int((row == EQUALS_TOKEN_ID).nonzero()[0].item())
        end = int((row[eq + 1 :] == END_TOKEN_ID).nonzero()[0].item()) + eq + 1
        labels[i, : eq + 1] = -100
        labels[i, end + 1 :] = -100
    return input_ids, labels


def forward_logits(
    model: torch.nn.Module,
    wrappers: dict[str, ComponentLinear],
    input_ids: Tensor,
    ablate: Optional[dict[str, list[int]]],
) -> Tensor:
    """Run the model, optionally ablating a set of components per module.

    ``ablate=None`` runs the original model (target mode). Otherwise every module
    runs in component mode with all masks at 1 except the listed indices at 0, and
    ``delta_mask=1`` so the result is the exact target output minus the ablated
    components' contributions.
    """
    b, s = input_ids.shape
    if ablate is None:
        clear_wrapper_masks(wrappers)
        with torch.no_grad():
            out = model(input_ids)
        assert isinstance(out, Tensor)
        return out
    for name, w in wrappers.items():
        w.mode = "component"
        mask = torch.ones(b, s, w.C, device=input_ids.device)
        idxs = ablate.get(name)
        if idxs:
            mask[:, :, idxs] = 0.0
        w.mask = mask
        w.delta_mask = torch.ones(b, s, device=input_ids.device)
        w.routing_mask = None
    with torch.no_grad():
        out = model(input_ids)
    clear_wrapper_masks(wrappers)
    assert isinstance(out, Tensor)
    return out


def answer_metrics(logits: Tensor, labels: Tensor) -> tuple[float, float, float]:
    """Return (token accuracy, exact-match fraction, cross-entropy) over answer positions."""
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    mask = shift_labels != -100
    preds = shift_logits.argmax(-1)
    token_acc = ((preds == shift_labels) & mask).sum().float() / mask.sum().float()
    exact = ((preds == shift_labels) | ~mask).all(dim=1).float().mean()
    ce = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.shape[-1]),
        shift_labels.reshape(-1),
        ignore_index=-100,
    )
    return token_acc.item(), exact.item(), ce.item()


def answer_position_mask(labels: Tensor) -> Tensor:
    """[B, S] bool mask of positions whose *next* token is a scored answer token."""
    mask = torch.zeros_like(labels, dtype=torch.bool)
    mask[:, :-1] = labels[:, 1:] != -100
    return mask


def ci_for(
    model: torch.nn.Module,
    wrappers: dict[str, ComponentLinear],
    ci_fn: torch.nn.Module,
    input_ids: Tensor,
) -> dict[str, Tensor]:
    """Run the CI function and return per-module ci_lower [B, S, C]."""
    clear_wrapper_masks(wrappers)
    with torch.no_grad():
        _ = model(input_ids)
        acts = {name: w.last_input for name, w in wrappers.items()}
        assert all(a is not None for a in acts.values())
        ci_lower, _u, _p = ci_fn({k: v for k, v in acts.items() if v is not None})
    return ci_lower


def live_components(
    ci_a: dict[str, Tensor],
    pos_a: Tensor,
    ci_b: dict[str, Tensor],
    pos_b: Tensor,
    threshold: float,
    cap: int,
) -> list[Component]:
    """Components whose mean CI over answer positions (in either set) exceeds threshold.

    Returns up to ``cap`` components, most active first.
    """
    scored: list[tuple[float, Component]] = []
    for name in ci_a:
        mean_a = ci_a[name][pos_a].mean(0)
        mean_b = ci_b[name][pos_b].mean(0)
        peak = torch.maximum(mean_a, mean_b)
        for c in range(peak.shape[0]):
            v = float(peak[c].item())
            if v > threshold:
                scored.append((v, (name, c)))
    scored.sort(key=lambda t: t[0], reverse=True)
    return [comp for _v, comp in scored[:cap]]


def group(components: list[Component]) -> dict[str, list[int]]:
    """Group a flat component list into {module: [indices]} for the ablation API."""
    out: dict[str, list[int]] = {}
    for name, c in components:
        out.setdefault(name, []).append(c)
    return out


def causal_selectivity(
    model: torch.nn.Module,
    wrappers: dict[str, ComponentLinear],
    candidates: list[Component],
    input_ids: Tensor,
    labels: Tensor,
    split: int,
) -> list[tuple[Component, float, float, float]]:
    """Ablate each candidate alone; score = (CE rise on group A) - (CE rise on group B).

    Rows [:split] are group A (the targeted class, e.g. carrying), rows [split:]
    are group B (control). Returns (component, score, dCE_A, dCE_B) sorted by score.
    """
    base = forward_logits(model, wrappers, input_ids, None)
    _a0, _e0, ce_a0 = answer_metrics(base[:split], labels[:split])
    _b0, _f0, ce_b0 = answer_metrics(base[split:], labels[split:])
    results: list[tuple[Component, float, float, float]] = []
    for name, c in candidates:
        logits = forward_logits(model, wrappers, input_ids, {name: [c]})
        _a, _e, ce_a = answer_metrics(logits[:split], labels[:split])
        _b, _f, ce_b = answer_metrics(logits[split:], labels[split:])
        d_a, d_b = ce_a - ce_a0, ce_b - ce_b0
        results.append(((name, c), d_a - d_b, d_a, d_b))
    results.sort(key=lambda t: t[1], reverse=True)
    return results


def report_ablation(
    label: str,
    model: torch.nn.Module,
    wrappers: dict[str, ComponentLinear],
    components: list[Component],
    input_ids: Tensor,
    labels: Tensor,
    split: int,
    name_a: str,
    name_b: str,
) -> None:
    """Ablate `components` together and print answer accuracy/CE for both groups."""
    logits = forward_logits(model, wrappers, input_ids, group(components))
    acc_a, ex_a, ce_a = answer_metrics(logits[:split], labels[:split])
    acc_b, ex_b, ce_b = answer_metrics(logits[split:], labels[split:])
    print(
        f"  {label:28s} | {name_a}: acc {acc_a:6.2%} exact {ex_a:6.2%} ce {ce_a:6.3f}"
        f"  ||  {name_b}: acc {acc_b:6.2%} exact {ex_b:6.2%} ce {ce_b:6.3f}"
    )


def run_experiment(
    title: str,
    name_a: str,
    name_b: str,
    set_a: list[tuple[int, int]],
    set_b: list[tuple[int, int]],
    top_k: int,
    model: torch.nn.Module,
    wrappers: dict[str, ComponentLinear],
    ci_fn: torch.nn.Module,
    seq_len: int,
    device: torch.device,
    rng: random.Random,
    ci_threshold: float,
    candidate_cap: int,
) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")
    ids_a, lab_a = build_batch(set_a, seq_len, device)
    ids_b, lab_b = build_batch(set_b, seq_len, device)
    input_ids = torch.cat([ids_a, ids_b], 0)
    labels = torch.cat([lab_a, lab_b], 0)
    split = ids_a.shape[0]

    base = forward_logits(model, wrappers, input_ids, None)
    acc_a, ex_a, ce_a = answer_metrics(base[:split], labels[:split])
    acc_b, ex_b, ce_b = answer_metrics(base[split:], labels[split:])
    print(
        f"baseline (no ablation)       | {name_a}: acc {acc_a:6.2%} exact {ex_a:6.2%} "
        f"ce {ce_a:6.3f}  ||  {name_b}: acc {acc_b:6.2%} exact {ex_b:6.2%} ce {ce_b:6.3f}"
    )

    ci_a = ci_for(model, wrappers, ci_fn, ids_a)
    ci_b = ci_for(model, wrappers, ci_fn, ids_b)
    pos_a = answer_position_mask(lab_a)
    pos_b = answer_position_mask(lab_b)
    candidates = live_components(ci_a, pos_a, ci_b, pos_b, ci_threshold, candidate_cap)
    print(f"live candidate components (CI > {ci_threshold}): {len(candidates)}")

    ranked = causal_selectivity(model, wrappers, candidates, input_ids, labels, split)
    print(
        f"\ntop {top_k} components by causal {name_a}-selectivity "
        f"(ablate-alone ΔCE_{name_a} − ΔCE_{name_b}):"
    )
    for (name, c), score, d_a, d_b in ranked[:top_k]:
        print(
            f"  {name:24s}[{c:4d}]  score {score:+7.3f}  "
            f"ΔCE_{name_a} {d_a:+7.3f}  ΔCE_{name_b} {d_b:+7.3f}"
        )

    top = [comp for comp, _s, _a, _b in ranked[:top_k]]
    module_counts: dict[str, int] = {}
    for name, _c in top:
        module_counts[name] = module_counts.get(name, 0) + 1
    print(
        f"  modules represented in top-{top_k}: "
        + ", ".join(f"{m}×{n}" for m, n in sorted(module_counts.items()))
    )

    print(f"\nablation results ({name_a} should break, {name_b} should survive):")
    report_ablation(
        f"top-{top_k} {name_a}-selective",
        model,
        wrappers,
        top,
        input_ids,
        labels,
        split,
        name_a,
        name_b,
    )
    pool = [c for c in candidates if c not in set(top)]
    rand = rng.sample(pool, min(top_k, len(pool)))
    report_ablation(
        f"{top_k} random live (control)",
        model,
        wrappers,
        rand,
        input_ids,
        labels,
        split,
        name_a,
        name_b,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Causally validate VPD subcomponents")
    parser.add_argument("--decomposition", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--n-per-set", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--ci-threshold", type=float, default=0.05)
    parser.add_argument("--candidate-cap", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device("auto")
    loaded = load_decomposition(
        args.decomposition, args.checkpoint, device, args.config
    )
    seq_len = loaded.cfg.seq_len
    rng = random.Random(args.seed)
    assert BEGIN_TOKEN_ID == tokenizer.encode("<begin>")[0]  # sanity: format matches

    # Carry test: both operands 2-5 digits so columns can carry.
    carry = sample_problems(rng, args.n_per_set, (2, 5), (2, 5), want_carry=True)
    nocarry = sample_problems(rng, args.n_per_set, (2, 5), (2, 5), want_carry=False)
    run_experiment(
        "EXPERIMENT 1 — CARRY",
        "carry",
        "nocarry",
        carry,
        nocarry,
        args.top_k,
        loaded.model,
        loaded.wrappers,
        loaded.ci_fn,
        seq_len,
        device,
        rng,
        args.ci_threshold,
        args.candidate_cap,
    )

    # Place-value test: ragged (5-digit + 1-digit) vs aligned (5-digit + 5-digit).
    ragged = sample_problems(rng, args.n_per_set, (5, 5), (1, 1))
    aligned = sample_problems(rng, args.n_per_set, (5, 5), (5, 5))
    run_experiment(
        "EXPERIMENT 2 — PLACE VALUE",
        "ragged",
        "aligned",
        ragged,
        aligned,
        args.top_k,
        loaded.model,
        loaded.wrappers,
        loaded.ci_fn,
        seq_len,
        device,
        rng,
        args.ci_threshold,
        args.candidate_cap,
    )


if __name__ == "__main__":
    main()
