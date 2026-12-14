"""Evaluation-only interpolation between complete, matched LoRA updates.

No PEFT weights are overwritten. Forward hooks substitute the selected modules'
LoRA contribution and are removed even if evaluation raises. For a recipient P
and a donor D, alpha interpolates the *effective* update:

    delta_W(alpha) = (1-alpha) s_P B_P A_P + alpha s_D B_D A_D.

Interpolating A and B separately does not implement this expression. A snapshot
is an in-memory object for the SAME loaded model, suitable for alignment.Policies'
sequential adapter loader. It is deliberately not a portable weight artifact.

Supported: one active, unmerged, bias-free standard LoRA adapter per selected
torch.nn.Linear, in eval mode. Quantized base layers, DoRA, mixed-batch adapters,
merged weights, training and concurrent forwards are rejected or unsupported.
Torch is imported lazily so --help and source inspection need no GPU packages.
"""

import math
import re
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Factors:
    block: int  # one based, matching the existing block-study reports
    projection: str
    adapter: str
    a: Any
    b: Any
    scale: float
    base_identity: int
    base_shape: tuple


@dataclass(frozen=True)
class Snapshot:
    model_identity: int
    label: str
    modules: dict[str, Factors]


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "This operation needs torch in your existing model environment"
        ) from exc
    return torch


def _active(module):
    value = getattr(module, "active_adapters", None)
    if value is None:
        value = getattr(module, "active_adapter", None)
    names = [value] if isinstance(value, str) else list(value or [])
    if len(names) != 1:
        raise ValueError("Exactly one active LoRA adapter is required")
    return names[0]


def _validate(module):
    torch = _torch()
    adapter = _active(module)
    if module.training or getattr(module, "disable_adapters", False):
        raise ValueError("LoRA must be enabled and in eval mode")
    if getattr(module, "merged", False) or getattr(module, "merged_adapters", []):
        raise ValueError("Merged LoRA is not supported")
    dora = getattr(module, "use_dora", {})
    uses_dora = dora.get(adapter, False) if isinstance(dora, dict) else bool(dora)
    if uses_dora:
        raise ValueError("DoRA is not supported")
    if getattr(module, "fan_in_fan_out", False):
        raise ValueError("Transposed/Conv1D LoRA is not supported")
    # Newer PEFT versions can dispatch other LoRA variants through this mapping.
    variant = getattr(module, "lora_variant", {})
    if isinstance(variant, dict) and variant.get(adapter) is not None:
        raise ValueError("Custom PEFT LoRA variants are not supported")
    base = module.get_base_layer()
    # Quantized Linear subclasses also inherit nn.Linear, so use exact type.
    if type(base) is not torch.nn.Linear:
        raise ValueError("Only an unquantized torch.nn.Linear base is supported")
    if base.weight.requires_grad:
        raise ValueError("Expected the frozen backbone used by alignment.Model")
    try:
        a, b = module.lora_A[adapter], module.lora_B[adapter]
        scale = float(module.scaling[adapter])
    except (KeyError, AttributeError) as exc:
        raise ValueError("Incomplete LoRA A/B/scaling configuration") from exc
    if type(a) is not torch.nn.Linear or type(b) is not torch.nn.Linear:
        raise ValueError("Expected standard Linear LoRA A and B factors")
    if a.bias is not None or b.bias is not None:
        raise ValueError("LoRA factor biases are not supported")
    if a.weight.ndim != 2 or b.weight.ndim != 2:
        raise ValueError("Expected matrix factors")
    if a.weight.shape[0] != b.weight.shape[1]:
        raise ValueError("A and B ranks differ")
    if (b.weight.shape[0], a.weight.shape[1]) != tuple(base.weight.shape):
        raise ValueError("Factors do not match the base projection")
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Expected positive finite LoRA scaling")
    dropout = getattr(module, "lora_dropout", {})
    if adapter in dropout and dropout[adapter].training:
        raise ValueError("LoRA dropout must be in eval mode")
    if a.weight.dtype != b.weight.dtype:
        raise ValueError("Mixed A/B dtypes are not supported")
    return adapter, a, b, scale, base


def _layout(model, projections):
    if model.training:
        raise ValueError("Call model.eval() before recording or intervening")
    wanted = set(projections)
    if not wanted or not wanted <= {"q_proj", "v_proj"}:
        raise ValueError("projections must contain q_proj and/or v_proj")
    result = {}
    for name, module in model.named_modules():
        projection = name.rsplit(".", 1)[-1]
        if projection not in wanted or not hasattr(module, "lora_A"):
            continue
        match = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
        if match is None:
            raise ValueError(f"Cannot find the block index for {name}")
        result[name] = (module, int(match.group(1)) + 1, projection)
    if not result:
        raise ValueError("No matching q_proj/v_proj LoRA modules found")
    return result


def capture(model, *, label="", projections=("q_proj", "v_proj")):
    """Copy just the active low-rank factors to CPU; retain their module identities."""
    torch = _torch()
    modules = {}
    with torch.no_grad():
        for name, (module, block, projection) in _layout(model, projections).items():
            adapter, a, b, scale, base = _validate(module)
            if not torch.isfinite(a.weight).all() or not torch.isfinite(b.weight).all():
                raise ValueError(f"Nonfinite active factors: {name}")
            modules[name] = Factors(
                block,
                projection,
                adapter,
                a.weight.detach().cpu().clone(),
                b.weight.detach().cpu().clone(),
                scale,
                id(base),
                tuple(base.weight.shape),
            )
    return Snapshot(id(model), label, modules)


def _stamp(tensor):
    # Loading under inference_mode can create tensors without a version counter.
    try:
        version = tensor._version
    except RuntimeError:
        version = None
    return (id(tensor), tensor.data_ptr(), tensor.dtype, tensor.device, version)


def effective_difference(recipient, donor):
    """Gauge-invariant Frobenius norms of complete scaled BA updates."""
    from .factor_math import effective_norms
    if recipient.base_shape != donor.base_shape:
        raise ValueError("Different projection shapes")
    return effective_norms(
        recipient.a.double().numpy(),
        recipient.b.double().numpy(),
        recipient.scale,
        donor.a.double().numpy(),
        donor.b.double().numpy(),
        donor.scale,
    )


@contextmanager
def interpolate(
    model, donor, *, blocks=None, projections=("q_proj", "v_proj"), alpha=1.0
):
    """Replace selected effective updates during a synchronous, no-grad evaluation.

    alpha=0 returns the original module outputs untouched. alpha=1 evaluates the
    donor update on the recipient's inputs, just as a complete A/B donor swap
    would. Other modules remain the recipient's. Intermediate alpha values use a
    sum of two low-rank maps, which may have rank up to twice the individual rank.

    No factor or active-adapter setting is written. A separate base-layer hook
    retains the original base output, so alpha=1 avoids subtracting a rounded
    recipient update. Callers must compare whole-donor output with direct donor
    loading on their actual dtype/device before interpreting selective results.

    Do not switch Policies.use(), train, merge adapters, or run concurrent
    forwards inside the context. Live factor changes are detected on execution.
    Handles are removed on every exit, including exceptions in model forward.
    """
    torch = _torch()
    if torch.is_grad_enabled():
        raise ValueError(
            "Use torch.no_grad() or torch.inference_mode() for interventions"
        )
    if donor.model_identity != id(model):
        raise ValueError("Donor must be captured from the same loaded model instance")
    if not math.isfinite(float(alpha)) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be finite and in [0, 1]")
    wanted_blocks = None if blocks is None else set(blocks)
    if wanted_blocks is not None and (
        not wanted_blocks or any(type(b) is not int or b < 1 for b in wanted_blocks)
    ):
        raise ValueError("blocks must be positive, one-based integers")
    layout = _layout(model, projections)
    selected = {
        n: row
        for n, row in layout.items()
        if wanted_blocks is None or row[1] in wanted_blocks
    }
    if (
        wanted_blocks is not None
        and {row[1] for row in selected.values()} != wanted_blocks
    ):
        raise ValueError("At least one requested block has no matching LoRA module")
    if not selected:
        raise ValueError("Empty intervention")
    current = capture(model, label="recipient", projections=projections)
    handles, manifest = [], []

    def install(name, module, original, target):
        adapter, a_layer, b_layer, scale, base = _validate(module)
        if (
            id(base) != target.base_identity
            or tuple(base.weight.shape) != target.base_shape
        ):
            raise ValueError(f"Donor does not share the base projection: {name}")
        if original.a.dtype != target.a.dtype or original.b.dtype != target.b.dtype:
            raise ValueError(f"Donor and recipient factor dtypes differ: {name}")
        if not torch.isfinite(target.a).all() or not torch.isfinite(target.b).all():
            raise ValueError(f"Nonfinite donor factors: {name}")
        device = a_layer.weight.device
        pa, pb = original.a.to(device), original.b.to(device)
        da, db = target.a.to(device), target.b.to(device)
        stamps = (_stamp(a_layer.weight), _stamp(b_layer.weight))
        base_stamp = _stamp(base.weight)
        saved_base = []

        def before(mod, args, kwargs):
            if torch.is_grad_enabled() or mod.training:
                raise RuntimeError("Intervention entered a training/gradient forward")
            if kwargs.get("adapter_names") is not None:
                raise RuntimeError("Mixed-batch adapters are unsupported")
            if len(args) != 1 or any(k != "adapter_names" for k in kwargs):
                raise RuntimeError("Expected the standard Linear forward(input) call")
            now, aa, bb, ss, current_base = _validate(mod)
            if (
                now != adapter
                or ss != scale
                or current_base is not base
                or _stamp(aa.weight) != stamps[0]
                or _stamp(bb.weight) != stamps[1]
                or _stamp(base.weight) != base_stamp
            ):
                raise RuntimeError(
                    "Weights/active adapter changed inside intervention context"
                )
            if stamps[0][-1] is None and not torch.equal(aa.weight, pa):
                raise RuntimeError("A changed inside intervention context")
            if stamps[1][-1] is None and not torch.equal(bb.weight, pb):
                raise RuntimeError("B changed inside intervention context")
            saved_base.clear()

        def remember(_, __, output):
            saved_base.append(output.clone())

        def after(_, args, kwargs, output):
            if len(saved_base) != 1:
                raise RuntimeError("Expected exactly one base Linear invocation")
            result = saved_base.pop()
            x = args[0].to(pa.dtype)

            def delta(a, b, scaling):
                return (
                    torch.nn.functional.linear(torch.nn.functional.linear(x, a), b)
                    * scaling
                )

            if alpha == 1:
                result = result + delta(da, db, target.scale)
            else:
                result = (
                    result
                    + (1 - alpha) * delta(pa, pb, original.scale)
                    + alpha * delta(da, db, target.scale)
                )
            if result.shape != output.shape:
                raise RuntimeError("Intervention changed the projection shape")
            return result.to(output.dtype)

        handles.append(module.register_forward_pre_hook(before, with_kwargs=True))
        handles.append(base.register_forward_hook(remember))
        handles.append(module.register_forward_hook(after, with_kwargs=True))

    try:
        for name, (module, block, projection) in selected.items():
            if name not in donor.modules:
                raise ValueError(f"Donor has no snapshot for {name}")
            original, target = current.modules[name], donor.modules[name]
            if original.base_identity != target.base_identity:
                raise ValueError(f"Different frozen backbone for {name}")
            manifest.append(
                {
                    "module": name,
                    "block": block,
                    "projection": projection,
                    "recipient_adapter": original.adapter,
                    "donor_adapter": target.adapter,
                    "recipient_rank": original.a.shape[0],
                    "donor_rank": target.a.shape[0],
                    **effective_difference(original, target),
                }
            )
            if alpha != 0:
                install(name, module, original, target)
        yield {"alpha": float(alpha), "donor": donor.label, "modules": manifest}
    finally:
        for handle in reversed(handles):
            handle.remove()
