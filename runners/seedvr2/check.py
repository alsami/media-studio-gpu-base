"""Build check of the vendored SeedVR2 port in the flux3klein venv. Argument: the port's folder.

CPU only, no weights: what was left out is not there, every module that is there imports with the lock's packages, and
the 7B transformer and the VAE are built from the port's own configs on the meta device, which allocates no weights.
What the kernels compute only a run on a GPU shows.
"""

import importlib
import importlib.util
import sys
from pathlib import Path

port = Path(sys.argv[1])

ABSENT = [
    "src/interfaces",
    "src/models/dit_3b",
    "src/optimization/gguf_dequant.py",
    "src/optimization/gguf_ops.py",
    "src/utils/downloads.py",
    "configs_3b",
    "inference_cli.py",
    "pos_emb.pt",
    "neg_emb.pt",
]
present = [path for path in ABSENT if (port / path).exists()]
assert not present, f"left out of the image, but there: {present}"

# Asked before the port is imported: its compatibility module puts a stand-in for flash_attn into sys.modules.
for name in ("comfy", "cv2", "flash_attn", "gguf"):
    assert importlib.util.find_spec(name) is None, f"{name} can be imported"

sys.path.insert(0, str(port))
modules = sorted(
    ".".join(path.relative_to(port).with_suffix("").parts).removesuffix(".__init__")
    for path in (port / "src").rglob("*.py")
)
for module in modules:
    importlib.import_module(module)

from src.utils import color_fix  # noqa: E402

try:
    color_fix.wavelet_reconstruction(None, None)
except RuntimeError:
    pass
else:
    raise AssertionError("src/utils/color_fix.py is not the replacement")

import spandrel  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from src.common.config import create_object, load_config  # noqa: E402

config = load_config(str(port / "configs_7b" / "main.yaml"))
OmegaConf.set_readonly(config, False)
vae = load_config(str(port / "src" / "models" / "video_vae_v3" / "s8_c16_t4_inflation_sd3.yaml"))
# The port fills these two in before it builds the VAE; the yaml leaves the defaults out.
vae.spatial_downsample_factor = vae.get("spatial_downsample_factor", 8)
vae.temporal_downsample_factor = vae.get("temporal_downsample_factor", 4)
config.vae.model = OmegaConf.merge(config.vae.model, vae)

for label, model_config in (("dit 7b", config.dit.model), ("vae", config.vae.model)):
    with torch.device("meta"):
        model = create_object(model_config)
    parameters = list(model.parameters())
    assert parameters and all(parameter.is_meta for parameter in parameters), label
    print(f"seedvr2 {label}: {sum(parameter.numel() for parameter in parameters) / 1e9:.2f} billion parameters")

print("seedvr2 port ok:", len(modules), "modules, spandrel", spandrel.__version__)
