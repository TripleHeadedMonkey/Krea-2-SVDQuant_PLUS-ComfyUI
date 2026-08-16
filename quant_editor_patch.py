"""Isolated ModelPatcher replacements using stock quantized module forwards."""
from __future__ import annotations
import copy

def apply_quant_state_patches(model, replacements):
    patcher=model.clone()
    diffusion=patcher.model.diffusion_model
    for layer,state in replacements.items():
        original=diffusion.get_submodule(layer)
        replacement=copy.copy(original)
        # A loaded QuantizedTensor is supplied by the integration layer. Replacing a copied
        # module's weight keeps the stock native INT8 forward and never mutates shared state.
        replacement.weight=state
        patcher.add_object_patch("diffusion_model.{}.forward".format(layer),replacement.forward)
    return patcher
