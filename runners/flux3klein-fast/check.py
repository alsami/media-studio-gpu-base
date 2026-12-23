"""Build check of the flux3klein-fast venv (B-654): the pinned Diffusers reads ComfyUI's INT8 files and calls comfy-kitchen's INT8 operation for them.

CPU only, no weights: one made-up linear layer in the INT8 ConvRot layout goes through Diffusers' ComfyLinear, answers like the float layer, and
comfy-kitchen is asked for `int8_linear` and nothing else. comfy-kitchen's CUDA library has to be in the wheel; that it is taken on a GPU, and its speed, only a
GPU shows.
"""

import sys
from importlib import metadata
from pathlib import Path

import accelerate
import comfy_kitchen
import peft
import torch
import torchvision
import transformers
from comfy_kitchen.registry import registry
from comfy_kitchen.tensor import QuantizedTensor
from diffusers import ComfyQuantizationConfig, Flux3Transformer2DModel, __version__ as diffusers_version
from diffusers.loaders import Flux3LoraLoaderMixin
from diffusers.modular_pipelines import Flux3DistilledAutoBlocks
from diffusers.quantizers.comfy.utils import ComfyLinear, ComfyQuantizedTensor

LAYOUT = "TensorWiseINT8Layout"

assert sys.prefix != sys.base_prefix, "the check runs with the base environment, not with the venv"
site = Path(sys.prefix)
for module in (torch, torchvision, transformers, accelerate, peft, comfy_kitchen):
    assert site in Path(module.__file__).parents, f"{module.__name__} is not the venv's own: {module.__file__}"
assert torch.version.cuda == "13.0", torch.version.cuda
assert next(Path(comfy_kitchen.__file__).parent.glob("backends/cuda/_C*.so"), None), "comfy-kitchen has no CUDA library"
licences = {Path(str(file)).name for file in metadata.files("comfy-kitchen") if "licenses" in str(file)}
assert {"LICENSE", "NOTICE"} <= licences, licences

Flux3DistilledAutoBlocks().sub_blocks.pop("prompt_upsampler")
assert hasattr(Flux3Transformer2DModel, "compile_repeated_blocks") and hasattr(Flux3LoraLoaderMixin, "load_lora_weights")
ComfyQuantizationConfig(compute_dtype=torch.bfloat16)

torch.manual_seed(0)
weight = torch.randn(64, 512)
inputs = torch.randn(4, 512, dtype=torch.bfloat16)
packed = QuantizedTensor.from_float(weight, LAYOUT, per_channel=True, convrot=True, convrot_groupsize=256)
layer = ComfyLinear(512, 64, bias=False, device="meta", dtype=torch.bfloat16)
layer.weight = torch.nn.Parameter(ComfyQuantizedTensor(packed._qdata, LAYOUT, packed._params).to(torch.bfloat16), requires_grad=False)

asked = []
choose = registry.get_implementation
registry.get_implementation = lambda operation, *args, **kwargs: (asked.append(operation), choose(operation, *args, **kwargs))[1]
with torch.no_grad():
    answer = layer(inputs).float()
del registry.get_implementation
expected = inputs.float() @ weight.T
error = ((answer - expected).norm() / expected.norm()).item()
assert asked == ["int8_linear"], asked
assert error < 0.02, error

print(
    f"flux3klein-fast venv ok: diffusers {diffusers_version} torch {torch.__version__} cuda {torch.version.cuda} "
    f"comfy-kitchen {metadata.version('comfy-kitchen')} transformers {transformers.__version__} peft {peft.__version__} int8 error {error:.4f}")
