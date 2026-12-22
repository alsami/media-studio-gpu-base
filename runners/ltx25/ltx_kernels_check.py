"""Build check of ltx-kernels in the ltx25 venv (B-659): needs no GPU, no weights and only public packages.

Run by the Dockerfile with the venv's interpreter. It stops the build with an AssertionError (a sentence says what is
wrong) or an import error, else prints `ltx25 ltx-kernels ok`. That the kernels compute is shown only by a run on a
Blackwell GPU.
"""

import importlib.metadata as metadata
import importlib.util
import sys
from pathlib import Path

# First: the extensions link torch's libraries and the CUDA 13 ones torch loads.
import torch

import all2all_cpp
import ltx_kernels.nvfp4
import nvfp4_cpp
import ops_cpp
from ltx_core.model.video_vae import decode_workspace
from ltx_core.model.video_vae.transformer import det_attn_rope, na_dsl_available
from ltx_core.quantization.nvfp4 import build_nvfp4_prequant_policy

site = Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"

for module in (all2all_cpp, ltx_kernels, nvfp4_cpp, ops_cpp):
    assert Path(module.__file__).is_relative_to(site), f"{module.__name__} is {module.__file__}, not a file of {site}"
# blockwise_cpp (FP8, not used by NVFP4) links the driver's libcuda, which no build machine has: it is not imported.
assert importlib.util.find_spec("blockwise_cpp"), "blockwise_cpp is missing"
assert callable(build_nvfp4_prequant_policy)

# cuBLASLt has the FP4 kernels. The image has CUDA 12.8's on the library path too; NVFP4 must use the one torch uses.
loaded = {line.split(maxsplit=5)[5].strip() for line in Path("/proc/self/maps").read_text().splitlines() if "libcublasLt" in line}
assert loaded and all(Path(file).is_relative_to(site) for file in loaded), f"nvfp4_cpp uses another cuBLASLt: {loaded}"

# Without ltx_kernels.vae the diffusion decoder keeps the paths it had before this package came in.
assert importlib.util.find_spec("ltx_kernels.vae") is None, "ltx_kernels.vae is installed and would change every decode"
assert not decode_workspace.available(), "the decoder has a kernel workspace"
assert det_attn_rope.run_abs_rope is None, "the decoder has the CuTe RoPE kernel"
assert not na_dsl_available(), "the decoder has the CuTe attention kernel"

# The wheel declares nvidia-cutlass-dsl, whose licence forbids redistribution; only ltx_kernels.vae imports it.
assert importlib.util.find_spec("cutlass") is None, "CUTLASS Python is in the public image"

print("ltx25 ltx-kernels ok:", metadata.version("ltx-kernels"), "torch", torch.__version__, "cuBLASLt", *sorted(loaded))
