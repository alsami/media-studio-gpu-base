"""Build check of the ltxtrain venv (B-362): needs no GPU, no weights and only public packages.

Run by the Dockerfile with the venv's interpreter and the path of the ltx25 venv's site-packages as the only argument.
It stops the build with an AssertionError (a sentence says what is wrong) or an import error, else prints `ltxtrain venv ok`.
"""

import importlib.metadata as metadata
import sys
import tempfile
from collections import Counter
from pathlib import Path

from pydantic import ValidationError

ltx25_site = Path(sys.argv[1]).resolve()
ltxtrain_site = Path(sys.prefix).resolve() / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"

import bitsandbytes
import ltx_core
import ltx_pipelines
import peft
import torch
import transformers
from optimum import quanto

import ltx_trainer
# What the training script and the preprocessing script import: the modules of the trainer, whose top-level imports
# (wandb, pillow-heif, einops, pandas, torchaudio and the rest) must all be in the venv or in ltx25.
import ltx_trainer.preprocessing.encode
import ltx_trainer.preprocessing.manifest
import ltx_trainer.preprocessing.media
import ltx_trainer.trainer
import ltx_trainer.training_strategies
from ltx_trainer.config import LtxTrainerConfig

# The packages of ltx25 are read from ltx25's folder and are in no other: not one file of them in ltxtrain's own
# site-packages, and no package installed in both venvs. Only the two site-packages folders are compared: importing
# torch imports setuptools, which puts its _vendor folder (its own copies of packaging and platformdirs) on sys.path.
for module in (torch, transformers, ltx_core, ltx_pipelines):
    file = Path(module.__file__).resolve()
    assert file.is_relative_to(ltx25_site), f"{module.__name__} is {file}, not a file of {ltx25_site}"
    assert not (ltxtrain_site / module.__name__).exists(), f"{module.__name__} is installed in {ltxtrain_site} too"
names = Counter(dist.metadata["Name"].lower().replace("_", "-") for dist in metadata.distributions(path=[str(ltxtrain_site), str(ltx25_site)]))
twice = sorted(name for name, count in names.items() if count > 1)
assert not twice, f"packages installed in both venvs: {twice}"
assert Path(ltx_trainer.__file__).resolve().is_relative_to(ltxtrain_site), "ltx_trainer is not in the ltxtrain venv"

# The trainer's own config model on a small video-only LoRA config of the kind a run writes: no audio block, the
# audio extraction skipped, the first frame as the condition, INT8 and the 8-bit optimizer of the low-VRAM config.
# The model and data paths must exist (its validators check), so they are an empty file and an empty folder.
with tempfile.TemporaryDirectory() as folder:
    model = Path(folder) / "model.safetensors"
    model.touch()
    data = Path(folder) / "precomputed"
    data.mkdir()
    raw = {
        "training_strategy": {
            "name": "flexible",
            "model": {"model_path": str(model)},
            "training_mode": "lora",
            "lora": {
                "rank": 16,
                "alpha": 16,
                "dropout": 0.0,
                "target_modules": ["attn1.to_k", "attn1.to_q", "attn1.to_v", "attn1.to_out.0"],
            },
            "quantization": "int8-quanto",
            "data": {
                "preprocessed_data_root": str(data),
                "resolution_buckets": [[448, 768, 89]],
                "skip_audio": True,
                "lora_trigger": "trigger phrase",
            },
            "video": {"is_generated": True, "latents_dir": "latents", "conditions": [{"type": "first_frame", "probability": 0.5}]},
            "optimizer": {"learning_rate": 1e-4, "optimizer_type": "adamw8bit", "gradient_checkpointing": True},
        },
        "optimization": {"steps": 10, "batch_size": 1, "mixed_precision_mode": "bf16"},
        "checkpoints": {"interval": 5},
        "output_dir": str(Path(folder) / "out"),
    }
    config = LtxTrainerConfig.from_dict(raw)
    strategy = config.training_strategy
    assert strategy.lora.rank == 16 and strategy.quantization == "int8-quanto" and strategy.audio is None
    assert strategy.data.skip_audio and strategy.video.conditions[0].type == "first_frame"
    # Given as [width, height, frames], kept by the trainer as (frames, height, width) (FlexibleDataConfig).
    assert tuple(strategy.data.resolution_buckets[0]) == (89, 768, 448)

    # A check that cannot fail proves nothing: a rank below 2 must be refused by the same model.
    raw["training_strategy"]["lora"]["rank"] = 1
    try:
        LtxTrainerConfig.from_dict(raw)
    except ValidationError:
        pass
    else:
        raise AssertionError("the config model accepted a LoRA rank of 1")

print(
    "ltxtrain venv ok:",
    "ltx-trainer", metadata.version("ltx-trainer"),
    "peft", peft.__version__,
    "optimum-quanto", metadata.version("optimum-quanto"), f"({quanto.__name__})",
    "bitsandbytes", bitsandbytes.__version__,
    "torch", torch.__version__, torch.__file__,
)
