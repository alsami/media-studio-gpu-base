"""Build check of the mesh3d venv (B-621, TRELLIS.2): needs no GPU, no weights and only public packages.

Run by the Dockerfile with the venv's interpreter, the folder that holds the copied `trellis2/` package (the one the
venv's trellis2.pth names) and the base environment's site-packages. It stops the build with an AssertionError (a sentence says what is wrong) or an import error,
else prints `mesh3d venv ok`.

What a build without a GPU cannot show is left to the first run on the box: the kernels of o-voxel, CuMesh and FlexGEMM
on sm_120, FlexGEMM's Triton kernels, xformers' attention on sm_120 and the pipeline with its weights.
"""

import importlib.metadata as metadata
import importlib.util
import io
import os
import sys
import sysconfig
from collections import Counter
from pathlib import Path
from unittest import mock

# The runner sets these before it imports trellis2; both config modules read them at import.
os.environ["ATTN_BACKEND"] = "xformers"
os.environ["SPARSE_ATTN_BACKEND"] = "xformers"

trellis2_root = Path(sys.argv[1]).resolve()
venv_site = Path(sysconfig.get_paths()["purelib"]).resolve()
base_site = Path(sys.argv[2]).resolve()

# Non-commercial code never enters the image: nvdiffrast and nvdiffrec (research or evaluation only), and flash-attn is
# not installed (the runner uses xformers).
for name in ("nvdiffrast", "nvdiffrec_render", "flash_attn", "flash_attn_interface", "utils3d"):
    assert importlib.util.find_spec(name) is None, f"{name} is importable, it must not be in the image"
try:
    import nvdiffrast  # noqa: F401
except ImportError:
    pass
else:
    raise AssertionError("import nvdiffrast succeeded, nvdiffrast must not be in the image")

import torch

assert torch.__version__.startswith("2.10.0"), torch.__version__
assert Path(torch.__file__).resolve().is_relative_to(base_site), f"torch is {torch.__file__}, not the base environment's"
assert not torch.cuda.is_available(), "the build check expects no GPU"


# The compiled extensions are in the wheels the builder stage made; their files are checked before their imports.
def extension_files(package: str) -> list[str]:
    folder = Path(importlib.util.find_spec(package).submodule_search_locations[0])
    return sorted(str(path.relative_to(folder.parent)) for path in folder.rglob("*.so"))


so_files = {package: extension_files(package) for package in ("o_voxel", "cumesh", "flex_gemm")}
for package, prefixes in {
    "o_voxel": ("o_voxel/_C.",),
    "cumesh": ("cumesh/_C.", "cumesh/_cumesh_xatlas."),
    "flex_gemm": ("flex_gemm/kernels/cuda.",),
}.items():
    for prefix in prefixes:
        assert any(name.startswith(prefix) for name in so_files[package]), f"{package} has no {prefix}*.so: {so_files[package]}"
# CuMesh is built without cubvh (its BVH carries NVIDIA's non-commercial licence of instant-ngp).
assert not any("_cubvh" in name for name in so_files["cumesh"]), so_files["cumesh"]
assert importlib.util.find_spec("cumesh.bvh") is None, "cumesh.bvh is there, CuMesh must be built without cubvh"

# FlexGEMM's Triton kernels pick their launch configs from the GPU's name when the module is imported, which needs a
# device. The check stands in a CUDA device for that import only (its compiled module is loaded for real), then the
# real answers are back.
with mock.patch("torch.cuda.is_available", return_value=True), mock.patch(
    "torch.cuda.get_device_name", return_value="NVIDIA GeForce RTX 5090"
):
    import flex_gemm
    from flex_gemm.ops.grid_sample import grid_sample_3d  # noqa: F401
    from flex_gemm.ops.spconv import sparse_submanifold_conv3d  # noqa: F401
assert not torch.cuda.is_available()

import cumesh
import o_voxel
import o_voxel.convert
from o_voxel.convert import flexible_dual_grid_to_mesh  # noqa: F401

assert importlib.util.find_spec("o_voxel.postprocess") is None, "o_voxel.postprocess is there, it imports nvdiffrast"
assert hasattr(cumesh, "CuMesh") and not hasattr(cumesh, "cuBVH")

import trellis2
import trellis2.pipelines
from trellis2.pipelines import Trellis2ImageTo3DPipeline, rembg, samplers
from trellis2.pipelines.rembg import BiRefNet  # noqa: F401
from trellis2.representations import Mesh, MeshWithVoxel  # noqa: F401
from trellis2.modules.attention import config as attention_config
from trellis2.modules.sparse import config as sparse_config
from trellis2.modules.sparse.conv import conv_flex_gemm  # noqa: F401
from trellis2.modules.image_feature_extractor import DinoV3FeatureExtractor
import trellis2.models as trellis2_models

assert Path(trellis2.__file__).resolve().is_relative_to(trellis2_root), f"trellis2 is {trellis2.__file__}, not under {trellis2_root}"
assert attention_config.BACKEND == "xformers", attention_config.BACKEND
assert sparse_config.ATTN == "xformers" and sparse_config.CONV == "flex_gemm", (sparse_config.ATTN, sparse_config.CONV)
# The model classes the image-to-3D pipeline.json names, and the sampler; none needs weights to be found.
for name in ("SparseStructureFlowModel", "SparseStructureDecoder", "SLatFlowModel", "ElasticSLatFlowModel", "FlexiDualGridVaeDecoder", "SparseUnetVaeDecoder"):
    getattr(trellis2_models, name)
assert hasattr(samplers, "FlowEulerGuidanceIntervalSampler")
Trellis2ImageTo3DPipeline()  # without models the constructor returns before it needs any

# xformers: its own kernels stop at compute capability 9.0, so on sm_120 it dispatches to PyTorch's flash attention
# (torch 2.10.0 for CUDA 12.8 has sm_120 kernels); that op must take the block-diagonal mask of the sparse attention.
import xformers
import xformers.ops as xops
from xformers.ops import fmha

assert xformers._has_cpp_library, "xformers' compiled library did not load"
assert fmha.BlockDiagonalMask in fmha.flash.FwOp.SUPPORTED_ATTN_BIAS_TYPES, fmha.flash.FwOp.SUPPORTED_ATTN_BIAS_TYPES
assert callable(xops.memory_efficient_attention)

# The DINOv3 conditioner reads the encoder's layers. transformers 5 keeps them under DINOv3ViTModel.model.layer; the
# Dockerfile's patch of trellis2/ follows that. A tiny random model on the CPU runs the patched code against the model's
# own encoder.
import torch.nn.functional as F
from transformers import DINOv3ViTConfig, DINOv3ViTModel

tiny = DINOv3ViTModel(DINOv3ViTConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, patch_size=16, image_size=32, num_register_tokens=4)).eval()
assert not hasattr(tiny, "layer"), "DINOv3ViTModel has .layer again, the patch of trellis2/ is wrong for this transformers"
extractor = object.__new__(DinoV3FeatureExtractor)
extractor.model = tiny
picture = torch.rand(1, 3, 32, 32)
with torch.no_grad():
    features = extractor.extract_features(picture)
    hidden = tiny.model(tiny.embeddings(picture), position_embeddings=tiny.rope_embeddings(picture)).last_hidden_state
assert torch.allclose(features, F.layer_norm(hidden, hidden.shape[-1:]), atol=1e-6), "the conditioner's features differ from the encoder's"

# BiRefNet's remote code (birefnet.py of the weights) imports these at the top; transformers refuses remote code whose
# imports are missing.
from einops import rearrange  # noqa: F401
from kornia.filters import laplacian  # noqa: F401
from timm.layers import DropPath, to_2tuple, trunc_normal_  # noqa: F401
from torchvision.models import resnet50, vgg16, vgg16_bn  # noqa: F401
from torchvision.ops import deform_conv2d  # noqa: F401
from transformers import AutoModelForImageSegmentation  # noqa: F401

# The voxel extraction route (marching cubes on the CPU) and the mesh file: a small sphere becomes a GLB in memory.
import cv2
import numpy
import plyfile
import scipy
import scipy.ndimage
import skimage
import trimesh
import zstandard
from skimage.measure import marching_cubes

grid = numpy.linspace(-1.0, 1.0, 24)
x, y, z = numpy.meshgrid(grid, grid, grid, indexing="ij")
volume = scipy.ndimage.gaussian_filter((x * x + y * y + z * z < 0.5).astype(numpy.float32), sigma=1.5)
vertices, faces, _, _ = marching_cubes(volume, level=0.5)
sphere = trimesh.Trimesh(vertices=vertices, faces=faces)
assert sphere.is_watertight, "the marching-cubes sphere is not watertight"
glb = io.BytesIO()
sphere.export(glb, file_type="glb")
assert glb.getvalue()[:4] == b"glTF", "trimesh did not write a GLB"

assert "nvdiffrast" not in sys.modules, "something imported nvdiffrast"

# Every package is once on the path: nothing of the base environment is installed again in the venv.
names = Counter(dist.metadata["Name"].lower().replace("_", "-") for dist in metadata.distributions(path=[str(venv_site), str(base_site)]))
twice = sorted(name for name, count in names.items() if count > 1)
assert not twice, f"packages installed in the base environment and the venv: {twice}"

print(
    "mesh3d venv ok:",
    "torch", torch.__version__, "cuda", torch.version.cuda,
    "xformers", xformers.__version__, "flash op", fmha.flash.FwOp.NAME,
    "transformers", metadata.version("transformers"),
    "torchvision", metadata.version("torchvision"),
    "o_voxel", metadata.version("o_voxel"),
    "cumesh", metadata.version("cumesh"),
    "flex_gemm", metadata.version("flex_gemm"),
    "trimesh", trimesh.__version__, "scipy", scipy.__version__, "skimage", skimage.__version__,
    "cv2", cv2.__version__, "plyfile", metadata.version("plyfile"), "zstandard", zstandard.__version__,
    "extensions", sorted(name for names_ in so_files.values() for name in names_),
    "glb bytes", len(glb.getvalue()),
)
