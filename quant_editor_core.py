"""Stream-friendly construction of native INT8 Quant Editor candidates."""
from __future__ import annotations
from dataclasses import dataclass
import json, math, time
import torch
from .quantize_krea2 import _quantize_raw, conf_tensor, svd_lowrank
from .quant_editor_rules import Region

@dataclass
class QuantLayerState:
    layer_name: str
    weight_key: str
    qdata: torch.Tensor
    weight_scale: torch.Tensor
    comfy_quant: torch.Tensor
    shape: tuple[int, ...]

def quantize_int8_layer(weight, groupsize=256, layer_name=""):
    qdata, params, _, conf = _quantize_raw(weight, "int8_tensorwise", groupsize)
    return QuantLayerState(layer_name, layer_name + ".weight", qdata.cpu(), params.scale.cpu(),
                           conf_tensor(conf), tuple(weight.shape))

def dequantize_int8_layer(state, device="cpu"):
    from .quantize_krea2 import QUANT_ALGOS, get_layout_class
    layout = get_layout_class(QUANT_ALGOS["int8_tensorwise"]["comfy_tensor_layout"])
    # comfy-kitchen layouts accept their parameter object; recover it through quantize
    # when no public constructor exists. Callers may attach the in-memory params for speed.
    params = getattr(state, "_params", None)
    if params is None:
        raise RuntimeError("dequantization requires the live comfy-kitchen parameter object")
    return layout.dequantize(state.qdata.to(device), params)

def read_quant_layer_state(handle, layer):
    q = handle.get_tensor(layer + ".weight")
    return QuantLayerState(layer, layer + ".weight", q, handle.get_tensor(layer + ".weight_scale"),
                           handle.get_tensor(layer + ".comfy_quant"), tuple(q.shape))

def _slice(region, shape):
    return (slice(region.o[0], region.o[1]), slice(region.i[0], region.i[1]))

def build_candidate_source(reference, current_reconstruction, edits):
    working = reference.clone()
    clamp_notes, svd_seconds = [], 0.0
    error = reference.float() - current_reconstruction.float()
    for edit in edits:
        if edit.strength == "base": continue
        sl = _slice(edit.region, reference.shape)
        if edit.method == "native":
            working[sl] = reference[sl]
        elif edit.method == "feedback":
            working[sl] = reference[sl] + float(edit.strength) * error[sl].to(reference.dtype)
        else:
            sub = error[sl]
            rank = min(edit.rank, *sub.shape)
            if rank != edit.rank: clamp_notes.append("{} rank {} clamped to {}".format(edit.target, edit.rank, rank))
            started = time.perf_counter(); left, right = svd_lowrank(sub, rank); svd_seconds += time.perf_counter()-started
            working[sl] = reference[sl] + float(edit.strength) * (left @ right).to(reference.dtype)
    return working, {"svd_time": svd_seconds, "rank_clamps": clamp_notes}

def candidate_metrics(reference, reconstructed, previous_qdata=None, qdata=None, previous_scale=None, scale=None):
    d = reference.float() - reconstructed.float(); norm = torch.linalg.matrix_norm(reference.float()).item()
    changed_codes = int((qdata != previous_qdata).sum()) if qdata is not None and previous_qdata is not None else 0
    return {"relative_frobenius_error": torch.linalg.matrix_norm(d).item()/norm if norm else 0.0,
            "rmse": torch.sqrt(torch.mean(d*d)).item(), "mae": torch.mean(d.abs()).item(),
            "maximum_absolute_error": d.abs().max().item(), "changed_int8_codes": changed_codes,
            "changed_code_percentage": 100*changed_codes/qdata.numel() if qdata is not None else 0.0,
            "changed_scales": int((scale != previous_scale).sum()) if scale is not None and previous_scale is not None else 0}
