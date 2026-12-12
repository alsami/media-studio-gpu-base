# media-studio-gpu-base

The public base image of Media Studio's GPU job: CUDA 12.8, Python 3.12, one base environment with torch, a venv for the FLUX 3 Klein runner, a venv for the LTX-2.5 runner, a venv for the Kandinsky 6 runner and a venv for the LTX-2.5 LoRA trainer that reads the LTX-2.5 venv's packages, every package from a lock with hashes. It holds no weights and no private code. The private repository builds a thin top layer on it (its job host and its runners) and serves the final image from its own registry.

Why a separate repository: the heavy part (several GB of torch and CUDA libraries) is public, so it builds here for free on GitHub's runners and is built once, not on every change of the private code.

## What is in it

| path | what |
|---|---|
| `Dockerfile` | the build; comments give the reason of each step |
| `base/requirements.lock` | the base environment (torch 2.10.0 for CUDA 12.8) |
| `runners/flux3klein/requirements.lock` | the FLUX 3 Klein packages over the base (diffusers 0.43.0, transformers, accelerate, torchvision, peft for the LoRA loader) |
| `runners/flux3klein/check.py` | the build check of the Klein venv's `peft` and LoRA loader |
| `runners/ltx25/requirements.lock` | the LTX-2.5 venv's packages (torch 2.13.0 for CUDA 13.0, natten, comfy-kitchen, CUTLASS Python, cuda-python and apache-tvm-ffi for Sol-Attn) |
| `runners/kandinsky6/requirements.lock` | the Kandinsky 6.0 Video Lite venv's packages (diffusers 0.43.0, torch 2.13.0 for CUDA 13.0, transformers, PyAV) |
| `runners/ltxtrain/requirements.lock` | the LoRA trainer's own packages (peft, optimum-quanto, bitsandbytes, wandb, pillow-heif, imageio-ffmpeg, OpenCV, pandas and what they need), resolved with the LTX-2.5 lock as constraints and holding none of its packages |
| `runners/ltxtrain/requirements.in` | the same, as the packages that were chosen, with the reason for each one left out |
| `runners/ltxtrain/check.py` | the build check of the trainer's venv |
| `runners/kandinsky6/requirements.in` | the same, as the versions that were chosen |
| `runners/ltx25/requirements.in` | the same, plus the commit of LTX-2 that `ltx-core` and `ltx-pipelines` are built from |

`ltx-trainer` 1.6.2 (Lightricks' LoRA trainer, `packages/ltx-trainer`) is built from the same `LTX_COMMIT` as `ltx-core`, in the same source stage and without an index.

The commit of NVIDIA's Sol-Attn (`sol-attn` 0.5.0, not on PyPI) is `SOL_COMMIT` in the Dockerfile, like `LTX_COMMIT` for LTX-2.

The `.in` files and the header of each lock say how the lock is made. The locks are the single source: change a version here, never in the private repository.

In the image:

- `/opt/media-studio-gpu/base/requirements.lock`, `/opt/media-studio-gpu/runners/{flux3klein,ltx25,kandinsky6,ltxtrain}/requirements.lock` and the four venvs `/opt/media-studio-gpu/runners/{flux3klein,ltx25,kandinsky6,ltxtrain}/.venv`.
- The base environment is the interpreter's own site-packages (`/usr/local/bin/python3`, Python in `/opt/python`); the FLUX venv sees it with `--system-site-packages`, the LTX and Kandinsky 6 venvs do not (each has its own torch 2.13.0 for CUDA 13.0). The `ltxtrain` venv has no torch of its own: its file `ltx25.pth` names the LTX-2.5 venv's `site-packages`, so `torch`, `transformers`, `ltx-core`, `ltx-pipelines` and every other package of the LTX-2.5 lock are those files, once, and the venv holds only the trainer and its own packages. It is a separate venv so that nothing is added to the clip runner's environment. Its lock leaves out `torchcodec` (only `torchaudio.load` needs it, and the trainer reads audio only for a training on audio) and the captioning packages (`openai`, `google-genai`, `scenedetect-headless`: nothing in training imports `ltx_trainer.captioning`); `requirements.in` gives the reasons.
- `/opt/media-studio-gpu-base/sol-attn/` holds what NVIDIA's repository gives with Sol-Attn: the commit (`SOURCE`), the licence statement of its README (`LICENSE-STATEMENT.md`; the repository has no `LICENSE` file, the README says Apache-2.0), `THIRD_PARTY_NOTICES.md` and the FlashAttention licence.
- `/opt/media-studio-gpu-base/ltx-trainer/` holds the trainer's licence (`LICENSE`, the Apache-2.0 text of the LTX-2 repository, which covers the code in it; the models have licences of their own) and `SOURCE` (the commit).
- `/opt/media-studio-gpu-base/` holds the five locks (`base.requirements.lock`, `flux3klein.requirements.lock`, `ltx25.requirements.lock`, `kandinsky6.requirements.lock`, `ltxtrain.requirements.lock`) and `REVISION`, the commit of this repository (also the label `org.opencontainers.image.revision`). A check in an image built on this one can compare installed versions with them.
- The environment variables of the Dockerfile (`UV_*`, `PYTHONUNBUFFERED`, `HF_HUB_OFFLINE`, ...). No `USER`, no `CMD`, no `WORKDIR`.

The build also checks what needs only public packages: the imports of both runners' libraries, the versions, natten with its CUDA kernels, Sol-Attn (the package and the kernel modules of SM89, SM90, SM100 and SM120 import, CUTLASS Python, the CUDA bindings and tvm-ffi are there, a CuTe tensor can be built from a CPU tensor, which runs the lazy tvm-ffi import of CUTLASS, and the package chooses its CuTe kernels, not the Triton fallback; the kernels compile on the first call on a GPU, which only a GPU shows), a Triton compile with gcc, and the OpenSSL 3 and CA bundle the job host needs. For the Klein venv it also imports `peft` and reads two tiny made-up LoRA files, written at build time on the CPU, through Diffusers' `Flux3LoraLoaderMixin.lora_state_dict`, one with `transformer.<module>` keys and one with `diffusion_model.<module>` keys, and prints `flux3klein peft ok: peft <version>` (the adapter on the FP8 layers is for a run on a GPU). For Kandinsky 6 it imports torch, diffusers and the pipeline classes `Kandinsky6TI2VAPipeline` (text or image to video and audio, run with `sample_audio=False` for a silent clip) and `Kandinsky6SRPipeline` (the VSR super resolution), and prints `kandinsky6 venv ok: diffusers <version> torch <version> cuda <version> ...`. For the trainer's venv, `runners/ltxtrain/check.py` imports `ltx_trainer` (its trainer, preprocessing and strategy modules, whose top-level imports need wandb, pillow-heif, einops and the rest), `peft`, `optimum.quanto` and `bitsandbytes` on the CPU, shows that `torch`, `transformers`, `ltx_core` and `ltx_pipelines` are files of the LTX-2.5 venv and not installed in the trainer's, that no package is found twice on the path, and that the trainer's own config model (`LtxTrainerConfig`) takes a small video-only LoRA config (and refuses a rank of 1); the Dockerfile hashes the listing of the LTX-2.5 venv's files before and after the stage and stops if it changed; it prints `ltxtrain venv ok: ...`. What no GPU shows is left to a run on one: the kernels of bitsandbytes and optimum-quanto. No weights are in the image; the private repository mounts them and adds the runner code.

## How it is built

`.github/workflows/build.yml`:

- A pull request builds the image without pushing. That build is the check of every change.
- A push to `main` that changes the Dockerfile, the locks or the workflow, and a run by hand (Actions > build > Run workflow), build and push `ghcr.io/alsami/media-studio-gpu-base:sha-<12 characters of the commit>` and `:latest`. The digest is in the job summary.
- The layer cache is `ghcr.io/alsami/media-studio-gpu-base-cache:layers` (`mode=max`), written by `main` only. The workflow frees about 30 GB of the runner first and prints `df -h` before and after.
- Platform `linux/amd64`, timeout 180 minutes, a build of `main` is never cancelled.
- Size of the trainer's venv (B-362): the lock's packages are about 610 MB installed (made with `uv pip install --target`, on 11 Dec 2026: imageio-ffmpeg's static ffmpeg 169 MB, bitsandbytes 121 MB, OpenCV 176 MB with its libraries, wandb 58 MB, pandas 46 MB), and there is no second torch. The image size before and after is not measured: it comes from the build of the pull request (the `df -h` after line and the pushed image's size); put the two numbers here after the first build.
- Size: the last build, with two torch venvs, used about 18 GB of the runner's 145 GB. The Kandinsky 6 venv is a third torch with its CUDA 13.0 libraries (about as large as the LTX one, an estimate of 7 to 8 GB in the image), which still fits; check the `df -h` after line of the first build and say here what it showed.

## Raise a package (change a version)

1. Change the `.in` file and regenerate the lock with the command in its header (uv, on any machine; the packages are public).
2. Open a pull request. The build proves the lock installs and the checks pass.
3. The owner merges. The run on `main` pushes the image; copy the digest from its summary.
4. In the private repository, set the pin to `ghcr.io/alsami/media-studio-gpu-base@sha256:<digest>`. Its build is the second gate: it adds its own checks and tests on top of this base, and a base that fails them is not used.

## First time

GHCR creates the package private after the first push. The owner sets it to **Public** once (GitHub > the package `media-studio-gpu-base` > Package settings > Change visibility) so the private repository's build can pull it without credentials. The cache package `media-studio-gpu-base-cache` can stay private; the workflow's token reads and writes it.

## Rules

See [CLAUDE.md](CLAUDE.md). No secrets, no weights and no private code belong here.
