"""Build check of the flux3train venv (B-382): needs no GPU, no weights and only public packages.

Run by the Dockerfile with the venv's interpreter, the path of the flux3klein venv's site-packages and the path of the
installed script. It stops the build with an AssertionError (a sentence says what is wrong) or an import error, else
prints `flux3train venv ok`.
"""

import contextlib
import importlib.metadata as metadata
import importlib.util
import io
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

flux3klein_site = Path(sys.argv[1]).resolve()
script = Path(sys.argv[2]).resolve()
flux3klein_python = flux3klein_site.parents[2] / "bin" / "python"
flux3train_site = Path(sys.prefix).resolve() / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"

import accelerate
import bitsandbytes
import datasets
import diffusers
import peft
import torch
import transformers

# What the script's start imports and where each one is: torch (the base environment, which the flux3klein venv sees
# through --system-site-packages and this one too), diffusers, transformers, accelerate and peft (flux3klein's
# site-packages through flux3klein.pth), bitsandbytes (this venv). Each must be the file the flux3klein venv itself uses,
# so no package is a second copy and the Klein runner and the trainer run the same code.
reference = subprocess.run(
    [str(flux3klein_python), "-c", "import torch, diffusers, transformers, accelerate, peft; print(*(m.__file__ for m in (torch, diffusers, transformers, accelerate, peft)), sep='\\n')"],
    check=True, capture_output=True, text=True,
).stdout.split()
for module, expected in zip((torch, diffusers, transformers, accelerate, peft), reference, strict=True):
    assert Path(module.__file__).resolve() == Path(expected).resolve(), f"{module.__name__} is {module.__file__}, the flux3klein venv uses {expected}"
    assert not (flux3train_site / module.__name__).exists(), f"{module.__name__} is installed in {flux3train_site} too"
for module in (diffusers, transformers, accelerate, peft):
    assert Path(module.__file__).resolve().is_relative_to(flux3klein_site), f"{module.__name__} is not a file of {flux3klein_site}"
assert Path(bitsandbytes.__file__).resolve().is_relative_to(flux3train_site), "bitsandbytes is not in the flux3train venv"
assert Path(datasets.__file__).resolve().is_relative_to(flux3train_site), "datasets is not in the flux3train venv"
assert torch.__version__.startswith("2.10.0"), f"torch {torch.__version__} is not the base environment's 2.10.0"
assert diffusers.__version__ == "0.43.0", f"diffusers {diffusers.__version__}: the script's check_min_version is set to 0.43.0"

# No package is installed in both venvs. Only the two site-packages folders are compared: importing torch imports
# setuptools, which puts its _vendor folder (its own copies of packaging and platformdirs) on sys.path.
names = Counter(dist.metadata["Name"].lower().replace("_", "-") for dist in metadata.distributions(path=[str(flux3train_site), str(flux3klein_site)]))
twice = sorted(name for name, count in names.items() if count > 1)
assert not twice, f"packages installed in both venvs: {twice}"

# The 8-bit AdamW that --use_8bit_adam takes, which the script reaches as bnb.optim.AdamW8bit.
assert hasattr(bitsandbytes.optim, "AdamW8bit"), "bitsandbytes has no optim.AdamW8bit"

# The script's --dataset_name path (per-picture captions from a metadata.jsonl) imports load_dataset from datasets.
from datasets import load_dataset
assert callable(load_dataset), "datasets has no load_dataset"

# The script as a program: --help runs its own imports (diffusers, peft, the Flux 3 classes), its check_min_version and
# its argument parser, and must exit 0.
help_run = subprocess.run([sys.executable, str(script), "--help"], capture_output=True, text=True)
assert help_run.returncode == 0, f"{script.name} --help exited {help_run.returncode}: {help_run.stderr[-2000:]}"
assert "--pretrained_model_name_or_path" in help_run.stdout and "--use_8bit_adam" in help_run.stdout, "--help does not list the script's options"

# The script's own parse_args on the options of the recipe in docs/spec/lora-training.md of the private repository:
# Klein Base, rank 32 with alpha 32, 1e-4 with 200 warm-up steps, AdamW with betas 0.9 and 0.95 in 8 bit, 4,000 steps with a
# checkpoint every 250, caption dropout 0.05, the two aspect ratio buckets of 1 MP, a short prompt, no tracker package.
# Nothing is started: parse_args only reads the command line and checks it.
spec = importlib.util.spec_from_file_location("train_dreambooth_lora_flux3_klein", script)
trainer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trainer)

with tempfile.TemporaryDirectory() as folder:
    arguments = [
        "--pretrained_model_name_or_path", "/models/flux-3-image-klein-base",
        "--instance_data_dir", folder,
        "--instance_prompt", "vqx",
        "--output_dir", str(Path(folder) / "out"),
        "--use_aspect_ratio_buckets",
        "--aspect_ratio_buckets", "768,1360;1360,768",
        "--rank", "32",
        "--lora_alpha", "32",
        "--learning_rate", "1e-4",
        "--lr_scheduler", "constant_with_warmup",
        "--lr_warmup_steps", "200",
        "--optimizer", "AdamW",
        "--use_8bit_adam",
        "--adam_beta1", "0.9",
        "--adam_beta2", "0.95",
        "--max_train_steps", "4000",
        "--checkpointing_steps", "250",
        "--caption_dropout", "0.05",
        "--max_sequence_length", "512",
        "--train_batch_size", "1",
        "--gradient_accumulation_steps", "1",
        "--gradient_checkpointing",
        "--cache_latents",
        "--mixed_precision", "bf16",
        "--seed", "42",
    ]
    args = trainer.parse_args(arguments)
    assert (args.rank, args.lora_alpha) == (32, 32), (args.rank, args.lora_alpha)
    assert args.learning_rate == 1e-4 and args.lr_scheduler == "constant_with_warmup" and args.lr_warmup_steps == 200
    assert args.optimizer == "AdamW" and args.use_8bit_adam and (args.adam_beta1, args.adam_beta2) == (0.9, 0.95)
    assert args.max_train_steps == 4000 and args.checkpointing_steps == 250 and args.caption_dropout == 0.05
    assert args.use_aspect_ratio_buckets and args.aspect_ratio_buckets == "768,1360;1360,768"
    assert args.max_sequence_length == 512 and args.mixed_precision == "bf16" and args.gradient_checkpointing and args.cache_latents
    # The default tracker is "tensorboard", which is not installed: accelerate skips it, so the run starts (requirements.in).
    assert args.report_to == "tensorboard", args.report_to
    # The buckets the script derives from the string must be the two sizes asked for.
    assert trainer.parse_buckets_string(args.aspect_ratio_buckets) == [(768, 1360), (1360, 768)]

    # A check that cannot fail proves nothing: no data source, and two, must be refused by the same function.
    with contextlib.redirect_stderr(io.StringIO()):
        for refused in (arguments[:2] + arguments[4:], arguments + ["--dataset_name", "x"]):
            try:
                trainer.parse_args(refused)
            except (ValueError, SystemExit):
                pass
            else:
                raise AssertionError(f"parse_args accepted {refused}")

print(
    "flux3train venv ok:",
    "diffusers", diffusers.__version__,
    "peft", peft.__version__,
    "bitsandbytes", bitsandbytes.__version__,
    "datasets", datasets.__version__,
    "accelerate", accelerate.__version__,
    "transformers", transformers.__version__,
    "torch", torch.__version__, torch.__file__,
)
