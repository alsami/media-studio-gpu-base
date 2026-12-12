"""Build check of the flux3klein venv: peft imports, and Diffusers' Flux 3 LoRA loader reads both key layouts.

CPU only, no weights: two tiny safetensors files are written to a temporary folder and read through
Flux3LoraLoaderMixin.lora_state_dict, the first step of pipe.load_lora_weights. The loader renames the keys of the
`diffusion_model.` layout (the one other trainers write) to the `transformer.` layout (the one Diffusers' script
writes), so both files must come back as the same keys. What a GPU run shows (the adapter on the FP8 layers) is not
checked here.
"""

import tempfile
from pathlib import Path

import peft
import torch
from diffusers.loaders import Flux3LoraLoaderMixin
from safetensors.torch import save_file

# (key in the transformer layout, key in the diffusion_model layout), without the prefix and the lora suffix.
LAYERS = [
    ("single_transformer_blocks.0.attn.to_q", "single_blocks.0.q_proj"),
    ("single_transformer_blocks.1.ff.linear_out", "single_blocks.1.mlp_out"),
    ("mode_blocks.2.attn.to_out.0", "content_mode_blocks.2.attn_out"),
]
SUFFIXES = {"lora_A.weight": (2, 4), "lora_B.weight": (4, 2)}


def tensors(prefix: str, index: int) -> dict[str, torch.Tensor]:
    return {
        f"{prefix}{layer[index]}.{suffix}": torch.zeros(shape)
        for layer in LAYERS
        for suffix, shape in SUFFIXES.items()
    }


expected = {f"transformer.{layer[0]}.{suffix}" for layer in LAYERS for suffix in SUFFIXES}

with tempfile.TemporaryDirectory() as folder:
    for name, prefix, index in (("transformer", "transformer.", 0), ("diffusion_model", "diffusion_model.", 1)):
        save_file(tensors(prefix, index), str(Path(folder) / f"{name}.safetensors"))
        state_dict = Flux3LoraLoaderMixin.lora_state_dict(folder, weight_name=f"{name}.safetensors")
        assert isinstance(state_dict, dict), (name, type(state_dict))
        assert set(state_dict) == expected, (name, sorted(set(state_dict) ^ expected))

print("flux3klein peft ok: peft", peft.__version__)
