# The public base of the GPU job image: CUDA 12.8 runtime, a pinned Python, one base environment with torch, and one venv
# per open-model runner (FLUX 3 Klein over the base and once more with its own torch for INT8, LTX-2.5 with its own torch) and the LoRA trainers'
# venvs: the LTX-2.5 one reads the LTX-2.5 venv's packages, the Klein one the Klein venv's. One more venv holds Blender's
# bpy 5.3.1 on its own Python 3.13, and the Blender Skills' scripts beside it. The mesh runner's venv (TRELLIS.2) is over
# the base too, with o-voxel, CuMesh and FlexGEMM built for sm_120 in a builder stage; nvdiffrast and nvdiffrec are never
# in the image (non-commercial), and nothing whose licence forbids redistribution (CUTLASS Python). No weights, no job
# host, no runner code: the private repository adds those on top and pins this image by digest.
# Every package comes from a lock with hashes; build-time checks that need only public packages run here.
# Built by .github/workflows/build.yml and published as ghcr.io/alsami/media-studio-gpu-base.

# 12.8 is the newest CUDA runtime driver 570 supports, the driver of serverless GPUs on Container Apps. The index digest
# Docker Hub answered for this tag on 16 Nov 2026. One ARG so the source stage and the image use the same one.
ARG CUDA_IMAGE=nvidia/cuda:12.8.2-runtime-ubuntu24.04@sha256:7e62235c5d6f22a57ec8ba51f1583634fdbbf4b08a15b42dc1a60f086145c210

# LTX-2's two packages at one commit of github.com/Lightricks/LTX-2: git fetches exactly that commit and the check stops
# the build if HEAD is another, so the commit is the pin. Upstream publishes no wheels of them. The CUDA image is reused
# (it is pulled anyway); only the two package folders leave this stage. The LoRA trainer (B-362), packages/ltx-trainer 1.6.2,
# is at the same commit: its folder, the repository's Apache-2.0 LICENSE and a SOURCE line leave this stage too.
FROM ${CUDA_IMAGE} AS ltx-source
ARG LTX_COMMIT=f0f2f8607189c78a72420b2b63cb1975b5eca179
RUN apt-get update \
 && apt-get install -y --no-install-recommends git ca-certificates \
 && rm -rf /var/lib/apt/lists/*
# The commit is written twice, here and in requirements.in (the lock's source of the two packages); one must not drift.
COPY runners/ltx25/requirements.in /tmp/ltx25.requirements.in
RUN test "$(grep -c "@${LTX_COMMIT}#" /tmp/ltx25.requirements.in)" = 2
WORKDIR /src/LTX-2
RUN git init -q \
 && git fetch -q --depth 1 https://github.com/Lightricks/LTX-2 "$LTX_COMMIT" \
 && git checkout -q FETCH_HEAD \
 && test "$(git rev-parse HEAD)" = "$LTX_COMMIT" \
 && grep -q '^version = "1.6.2"$' packages/ltx-trainer/pyproject.toml \
 && grep -q 'Apache License' LICENSE \
 && printf 'ltx-trainer 1.6.2 from https://github.com/Lightricks/LTX-2, commit %s, folder packages/ltx-trainer, licence Apache-2.0 (LICENSE of the repository)\n' "$LTX_COMMIT" > /src/LTX-2/SOURCE

# Diffusers at one commit of its main branch (B-654), for the flux3klein-fast venv: the release 0.43.0 cannot read ComfyUI's INT8 files. The same pin as
# LTX-2. Only what the package is built from leaves this stage. When a release has ComfyQuantizationConfig, the lock takes it and this stage goes.
FROM ltx-source AS diffusers-source
ARG DIFFUSERS_COMMIT=e4de37173a69081565cd9f93feb7861351122423
COPY runners/flux3klein-fast/requirements.in /tmp/flux3klein-fast.requirements.in
RUN test "$(grep -c "@${DIFFUSERS_COMMIT}$" /tmp/flux3klein-fast.requirements.in)" = 1
WORKDIR /src/diffusers
RUN git init -q \
 && git fetch -q --depth 1 https://github.com/huggingface/diffusers "$DIFFUSERS_COMMIT" \
 && git checkout -q FETCH_HEAD \
 && test "$(git rev-parse HEAD)" = "$DIFFUSERS_COMMIT" \
 && grep -q 'Apache License' LICENSE \
 && test -f src/diffusers/quantizers/comfy/comfy_quantizer.py \
 && mkdir /out \
 && cp -r setup.py pyproject.toml MANIFEST.in README.md LICENSE src /out/

# ltx-kernels (B-659), LTX-2's CUDA kernels for NVFP4 weights, at the commit above: packages/ltx-kernels, prepared here for
# the builder stage below. Its setup.py would fetch NVIDIA's CUTLASS headers while it builds, so they are fetched here at
# the commit setup.py names (the check compares the two), the same pin as LTX-2. The one patch, checked with grep:
# ltx_kernels/vae is removed. LTX-2's diffusion decoder uses that folder as soon as it can be imported, with any
# transformer file, so it would change the decode of every clip; it is also the only part that imports CUTLASS Python.
# NVFP4 needs neither. With the sources leave the licences of what is compiled in: LTX-2 (Apache-2.0), the CUTLASS
# headers (BSD-3-Clause) and fast-hadamard-transform (BSD-3-Clause), whose headers in csrc/ops/include name only their
# author; fast_hadamard_transform_special.h is that project's file, byte for byte, at the commit here.
FROM ltx-source AS ltx-kernels-source
ARG CUTLASS_COMMIT=afa1772203677c5118fcd82537a9c8fefbcc7008
ARG FHT_COMMIT=e7706faf8d1c3b9f241e36860640ad1dac644ede
WORKDIR /src
RUN fetch() { git init -q "$1" && git -C "$1" remote add origin "$2" && git -C "$1" sparse-checkout set --no-cone $4 \
      && git -C "$1" fetch -q --depth 1 --filter=blob:none origin "$3" && git -C "$1" checkout -q FETCH_HEAD \
      && test "$(git -C "$1" rev-parse HEAD)" = "$3"; } \
 && fetch cutlass https://github.com/NVIDIA/cutlass "$CUTLASS_COMMIT" "/include /LICENSE.txt" \
 && fetch fht https://github.com/Dao-AILab/fast-hadamard-transform "$FHT_COMMIT" "/LICENSE /AUTHORS" \
 && test -f cutlass/include/cutlass/cutlass.h \
 && cp -r LTX-2/packages/ltx-kernels ltx-kernels \
 && grep -q "^CUTLASS_REF = \"$CUTLASS_COMMIT\"" ltx-kernels/setup.py \
 && grep -q '^version = "1.6.2"$' ltx-kernels/pyproject.toml \
 && grep -q '^license = "Apache-2.0"$' ltx-kernels/pyproject.toml \
 && rm -r ltx-kernels/src/ltx_kernels/vae \
 && sed -i '/^\[tool\.setuptools\.package-data\]$/d; /^"ltx_kernels\.vae" = /d' ltx-kernels/pyproject.toml \
 && ! grep -q 'vae' ltx-kernels/pyproject.toml \
 && ! grep -rqE 'ltx_kernels\.vae|(import|from) cutlass' ltx-kernels/src \
 && mkdir -p /out/ltx-kernels \
 && cp LTX-2/LICENSE /out/ltx-kernels/LICENSE \
 && cp cutlass/LICENSE.txt /out/ltx-kernels/LICENSE.cutlass \
 && cp fht/LICENSE /out/ltx-kernels/LICENSE.fast-hadamard-transform \
 && cp fht/AUTHORS /out/ltx-kernels/AUTHORS.fast-hadamard-transform \
 && printf '%s\n' \
      "ltx-kernels 1.6.2 from https://github.com/Lightricks/LTX-2, commit $(git -C LTX-2 rev-parse HEAD), folder packages/ltx-kernels (Apache-2.0, LICENSE); changed: src/ltx_kernels/vae and its package-data line in pyproject.toml are removed" \
      "compiled in: CUTLASS headers from https://github.com/NVIDIA/cutlass, commit $CUTLASS_COMMIT (BSD-3-Clause, LICENSE.cutlass)" \
      "compiled in: headers of https://github.com/Dao-AILab/fast-hadamard-transform as LTX-2 changed them, Copyright (c) 2023, Tri Dao (BSD-3-Clause, LICENSE.fast-hadamard-transform and AUTHORS.fast-hadamard-transform of commit $FHT_COMMIT)" \
      > /out/ltx-kernels/SOURCE

# Sol-Attn (B-342), NVIDIA's sparse attention kernels, at one commit of github.com/NVlabs/Sana (branch sol-engine, the
# commit of 30 Nov 2026): the package `sol-attn` 0.5.0 is not on PyPI, only in that repository under
# techniques/sparse_backends. Same pin as LTX-2: git fetches exactly that commit (only the one folder and the README, which
# holds the licence statement) and the check stops the build if HEAD is another. The final stage builds the package from
# that folder, without an index.
FROM ${CUDA_IMAGE} AS sol-source
ARG SOL_COMMIT=b4f23614124de8333141ca08ecf847b81db8dd5b
RUN apt-get update \
 && apt-get install -y --no-install-recommends git ca-certificates \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /src/Sana
RUN git init -q \
 && git remote add origin https://github.com/NVlabs/Sana \
 && git sparse-checkout set --no-cone /README.md /techniques/sparse_backends \
 && git fetch -q --depth 1 --filter=blob:none origin "$SOL_COMMIT" \
 && git checkout -q FETCH_HEAD \
 && test "$(git rev-parse HEAD)" = "$SOL_COMMIT" \
 && test -f techniques/sparse_backends/pyproject.toml \
 && grep -q 'Apache-2.0' README.md \
 && printf 'sol-attn from https://github.com/NVlabs/Sana, commit %s, folder techniques/sparse_backends\n' "$SOL_COMMIT" > /src/Sana/SOURCE

# The Blender Skills (github.com/EL4CTEO/blender-skills, MIT): the skills tree and the licence at one commit, the same pin
# as LTX-2: git fetches exactly that commit and the check stops the build if HEAD is another. Only skills/ and LICENSE
# leave this stage, with a SOURCE line. The scripts are data here: nothing of the repository is run.
FROM ${CUDA_IMAGE} AS blender-skills-source
ARG BLENDER_SKILLS_COMMIT=164b01d081a3a45920402b527c0dddb4b02a3b14
RUN apt-get update \
 && apt-get install -y --no-install-recommends git ca-certificates \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /src/blender-skills
RUN git init -q \
 && git fetch -q --depth 1 https://github.com/EL4CTEO/blender-skills "$BLENDER_SKILLS_COMMIT" \
 && git checkout -q FETCH_HEAD \
 && test "$(git rev-parse HEAD)" = "$BLENDER_SKILLS_COMMIT" \
 && test -d skills \
 && grep -q 'MIT License' LICENSE \
 && mkdir /out \
 && cp -r skills LICENSE /out/ \
 && printf 'blender-skills from https://github.com/EL4CTEO/blender-skills, commit %s, folders skills/ and LICENSE (MIT)\n' "$BLENDER_SKILLS_COMMIT" > /out/SOURCE

# TRELLIS.2 (B-621, the mesh runner) and its two CUDA libraries at one commit each, the same pin as LTX-2: git fetches
# exactly that commit and the check stops the build if HEAD is another; the commits are those of 21 Dec 2026. All three
# are MIT. TRELLIS.2's one submodule (Eigen, headers of o-voxel) is fetched at the commit TRELLIS.2 names for it.
# The sources are patched here, each patch checked with grep, so the image holds nothing non-commercial:
#   - o-voxel: o_voxel/__init__.py no longer imports `postprocess`, and that module is removed. It imports nvdiffrast at
#     the top (non-commercial, research or evaluation only), and the pipeline imports o_voxel.convert, which would load it.
#   - CuMesh is built without its cubvh submodule (not fetched, its extension removed from setup.py, `bvh` and `remeshing`
#     removed from the package): cubvh's BVH comes from instant-ngp and carries NVIDIA's non-commercial licence
#     (third_party/cubvh/LICENSE_NVIDIA). Only CuMesh's remesh uses it, which the runner never calls; the pipeline uses
#     CuMesh's own fill_holes and simplify.
#   - trellis2/: transformers 5 moved DINOv3ViTModel's layers to .model.layer; the conditioner (and the trainer's copy of
#     it) read .layer, so both read .model.layer now (TRELLIS.2 issue #143). check.py runs the patched code on a tiny model.
# Out of this stage: the three source trees for the builder, and trellis2/ (it has no setup.py) with the licences of
# TRELLIS.2, CuMesh, FlexGEMM and xatlas (compiled into CuMesh) and a SOURCE line naming the commits and the patches.
FROM ${CUDA_IMAGE} AS mesh3d-source
ARG TRELLIS2_COMMIT=75fbf0183001ed9876c8dbb35de6b68552ee08bd
ARG CUMESH_COMMIT=12289e1062f0603f2f0d0771b02e1395d247f26f
ARG FLEXGEMM_COMMIT=6dd94a859c26ee8246888502eada3dd8ad85532e
RUN apt-get update \
 && apt-get install -y --no-install-recommends git ca-certificates \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /src
RUN fetch() { mkdir "$1" && git -C "$1" init -q && git -C "$1" fetch -q --depth 1 "$2" "$3" && git -C "$1" checkout -q FETCH_HEAD \
      && test "$(git -C "$1" rev-parse HEAD)" = "$3" && grep -q 'MIT License' "$1/LICENSE"; } \
 && fetch TRELLIS.2 https://github.com/microsoft/TRELLIS.2 "$TRELLIS2_COMMIT" \
 && fetch CuMesh https://github.com/JeffreyXiang/CuMesh "$CUMESH_COMMIT" \
 && fetch FlexGEMM https://github.com/JeffreyXiang/FlexGEMM "$FLEXGEMM_COMMIT" \
 && git -C TRELLIS.2 submodule update -q --init --depth 1 o-voxel/third_party/eigen \
 && test -f TRELLIS.2/o-voxel/third_party/eigen/Eigen/Core \
 && sed -i '/^    postprocess,$/d' TRELLIS.2/o-voxel/o_voxel/__init__.py \
 && rm TRELLIS.2/o-voxel/o_voxel/postprocess.py \
 && ! grep -rq 'postprocess\|nvdiffrast' TRELLIS.2/o-voxel/o_voxel \
 && sed -i '/^    # cubvh$/,/^    ),$/d' CuMesh/setup.py \
 && ! grep -q 'cubvh' CuMesh/setup.py \
 && grep -q 'name="cumesh._C"' CuMesh/setup.py && grep -q 'name="cumesh._cumesh_xatlas"' CuMesh/setup.py \
 && sed -i '/^from \. import remeshing$/d; /^from \.bvh import cuBVH$/d' CuMesh/cumesh/__init__.py \
 && rm CuMesh/cumesh/bvh.py CuMesh/cumesh/remeshing.py \
 && ! grep -rq 'bvh\|remeshing' CuMesh/cumesh \
 && test -z "$(ls -A CuMesh/third_party/cubvh)" \
 && grep -q 'enumerate(self.model.layer)' TRELLIS.2/trellis2/modules/image_feature_extractor.py \
 && sed -i 's/enumerate(self\.model\.layer)/enumerate(self.model.model.layer)/' \
      TRELLIS.2/trellis2/modules/image_feature_extractor.py TRELLIS.2/trellis2/trainers/flow_matching/mixins/image_conditioned.py \
 && ! grep -rq 'self\.model\.layer\b' TRELLIS.2/trellis2 \
 && grep -q 'enumerate(self.model.model.layer)' TRELLIS.2/trellis2/modules/image_feature_extractor.py \
 && mkdir -p /out/trellis2 \
 && cp -r TRELLIS.2/trellis2 /out/trellis2/trellis2 \
 && cp TRELLIS.2/LICENSE /out/trellis2/LICENSE \
 && cp CuMesh/LICENSE /out/trellis2/LICENSE.CuMesh \
 && cp CuMesh/third_party/xatlas/LICENSE /out/trellis2/LICENSE.xatlas \
 && cp FlexGEMM/LICENSE /out/trellis2/LICENSE.FlexGEMM \
 && printf '%s\n' \
      "trellis2/ and o-voxel from https://github.com/microsoft/TRELLIS.2, commit $TRELLIS2_COMMIT (MIT, LICENSE); patched: trellis2/ reads DINOv3ViTModel.model.layer (transformers 5), o_voxel does not import or ship postprocess (nvdiffrast)" \
      "cumesh from https://github.com/JeffreyXiang/CuMesh, commit $CUMESH_COMMIT (MIT, LICENSE.CuMesh; xatlas MIT, LICENSE.xatlas); built without third_party/cubvh (NVIDIA non-commercial licence), so without cuBVH and remeshing" \
      "flex_gemm from https://github.com/JeffreyXiang/FlexGEMM, commit $FLEXGEMM_COMMIT (MIT, LICENSE.FlexGEMM)" \
      > /out/trellis2/SOURCE

# The wheels of the three CUDA libraries, built on the CUDA 12.8 devel image (nvcc; Ubuntu 24.04's gcc 13, which TRELLIS.2
# issue #143 built with) against the base lock's torch 2.10.0 on the same uv Python 3.12.13 as the image. Index digest
# Docker Hub answered for this tag on 21 Dec 2026. There is no GPU at build time, so the architecture is named:
# TORCH_CUDA_ARCH_LIST=12.0 (the box's RTX 5090, sm_120; torch's cpp_extension reads it, the GPU_ARCHS of the three
# setup.py files is for ROCm only). Each wheel is built by setuptools' PEP 517 backend in the build venv, without
# isolation, so it compiles against exactly that torch; cuobjdump shows that every CUDA module has sm_120 code. Only the
# wheels leave this stage. MAX_JOBS keeps nvcc within the runner's memory.
FROM nvidia/cuda:12.8.2-devel-ubuntu24.04@sha256:7fc48a36965c6d0e5c9717dd899b2851cabb2dfef43d95dd12046a2d40bdc90f AS mesh3d-builder
COPY --from=ghcr.io/astral-sh/uv:0.13.8@sha256:5cc1805e2426484abca4ad46ea783bab281fdb225fd82d8ce6d66a81254bac85 /uv /usr/local/bin/uv
ENV UV_NO_CACHE=1 \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PYTHON_PREFERENCE=only-managed \
    TORCH_CUDA_ARCH_LIST=12.0 \
    MAX_JOBS=4
RUN apt-get update \
 && apt-get install -y --no-install-recommends g++ ninja-build \
 && rm -rf /var/lib/apt/lists/*
COPY base/requirements.lock /tmp/base.requirements.lock
RUN uv python install 3.12.13 \
 && uv venv --python 3.12.13 /build/venv \
 && uv pip install --python /build/venv/bin/python --require-hashes --only-binary :all: -r /tmp/base.requirements.lock
COPY --from=mesh3d-source /src/TRELLIS.2/o-voxel /build/src/o-voxel
COPY --from=mesh3d-source /src/CuMesh /build/src/CuMesh
COPY --from=mesh3d-source /src/FlexGEMM /build/src/FlexGEMM
RUN mkdir /wheels \
 && for project in o-voxel CuMesh FlexGEMM; do \
      (cd "/build/src/$project" && /build/venv/bin/python -c "import setuptools.build_meta as backend; print(backend.build_wheel('/wheels'))") || exit 1; \
    done \
 && ls -l /wheels \
 && test "$(ls /wheels/*.whl | wc -l)" = 3 \
 && mkdir /tmp/unpacked \
 && for wheel in /wheels/*.whl; do /build/venv/bin/python -m zipfile -e "$wheel" /tmp/unpacked; done \
 && for module in o_voxel/_C cumesh/_C flex_gemm/kernels/cuda; do \
      so="$(ls /tmp/unpacked/$module.*.so)" && cuobjdump --list-elf "$so" | grep -q 'sm_120' \
      && echo "$module: $(cuobjdump --list-elf "$so" | grep -o 'sm_[0-9]*' | sort | uniq -c | tr '\n' ' ')" || exit 1; \
    done \
 && test -f /tmp/unpacked/cumesh/_cumesh_xatlas.*.so \
 && ! ls /tmp/unpacked/cumesh/_cubvh* 2>/dev/null \
 && rm -rf /tmp/unpacked

# The wheel of ltx-kernels (B-659), built like the three above but for the LTX-2.5 venv: on the CUDA 13.0 devel image (the
# CUDA of that venv's torch 2.13.0) against exactly the ltx25 lock's packages, without isolation. Index digest Docker Hub
# answered for this tag on 22 Dec 2026. TORCH_CUDA_ARCH_LIST=12.0 builds nvfp4_cpp for sm_120a and the rest for sm_120.
# CUTLASS_DIR gives setup.py the fetched headers, and the build step has no network, so nothing else can come in.
# setup.py leaves nvfp4_cpp out without an error when nvcc cannot target the GPU: the check requires each of the four
# extensions with sm_120 code, and that ltx_kernels/vae is not in the wheel. Only the wheel leaves this stage.
FROM nvidia/cuda:13.0.2-devel-ubuntu24.04@sha256:5dc1bca23d05bd37b011be68ec470c03b403a5da07ec3a86e41af9470e9d0cc6 AS ltx-kernels-builder
COPY --from=ghcr.io/astral-sh/uv:0.13.8@sha256:5cc1805e2426484abca4ad46ea783bab281fdb225fd82d8ce6d66a81254bac85 /uv /usr/local/bin/uv
ENV UV_NO_CACHE=1 \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PYTHON_PREFERENCE=only-managed \
    CUDA_HOME=/usr/local/cuda \
    CUTLASS_DIR=/build/src/cutlass \
    TORCH_CUDA_ARCH_LIST=12.0 \
    MAX_JOBS=4
RUN apt-get update \
 && apt-get install -y --no-install-recommends g++ ninja-build \
 && rm -rf /var/lib/apt/lists/*
COPY runners/ltx25/requirements.lock /tmp/ltx25.requirements.lock
RUN uv python install 3.12.13 \
 && uv venv --python 3.12.13 /build/venv \
 && uv pip install --python /build/venv/bin/python --require-hashes --no-deps --only-binary :all: -r /tmp/ltx25.requirements.lock
COPY --from=ltx-kernels-source /src/cutlass /build/src/cutlass
COPY --from=ltx-kernels-source /src/ltx-kernels /build/src/ltx-kernels
RUN --network=none mkdir /wheels \
 && cd /build/src/ltx-kernels \
 && /build/venv/bin/python -c "import setuptools.build_meta as backend; print(backend.build_wheel('/wheels'))" \
 && ls -l /wheels \
 && test "$(ls /wheels/*.whl | wc -l)" = 1 \
 && /build/venv/bin/python -m zipfile -e /wheels/*.whl /tmp/unpacked \
 && for module in nvfp4_cpp ops_cpp all2all_cpp blockwise_cpp; do \
      so="$(ls /tmp/unpacked/$module.*.so)" && cuobjdump --list-elf "$so" | grep -q 'sm_120' \
      && echo "$module: $(cuobjdump --list-elf "$so" | grep -o 'sm_[0-9a-z]*' | sort | uniq -c | tr '\n' ' ')" \
      || { echo "The wheel has no $module with sm_120 code." >&2; exit 1; }; \
    done \
 && test -f /tmp/unpacked/ltx_kernels/nvfp4/functional.py \
 && test ! -e /tmp/unpacked/ltx_kernels/vae \
 && rm -rf /tmp/unpacked

# SeedVR2 (B-784), the upscaler: the standalone code of github.com/numz/ComfyUI-SeedVR2_VideoUpscaler (Apache-2.0) at one commit, the same pin as LTX-2. Only what
# inference with the 7B model needs leaves this stage, listed by name: not its ComfyUI nodes, its command line, its downloads, GGUF code, the 3B model, or its
# colour fix, whose function names are those of a non-commercial project's and which names no source. runners/seedvr2 holds the three small files that stand in
# (the model registry, the colour fix and the alpha upscaler, which needs OpenCV). The one patch, checked with grep: core/infer.py takes `na` from dit_3b,
# a file identical to dit_7b's (the build compares them), so it reads it from dit_7b.
FROM ${CUDA_IMAGE} AS seedvr2-source
ARG SEEDVR2_COMMIT=f7362118d67db1045f4374428a0f5c814c7d0b7a
RUN apt-get update \
 && apt-get install -y --no-install-recommends git ca-certificates \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /src/seedvr2
COPY runners/seedvr2/model_registry.py runners/seedvr2/color_fix.py runners/seedvr2/alpha_upscaling.py /tmp/replacements/
RUN git init -q \
 && git fetch -q --depth 1 https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler "$SEEDVR2_COMMIT" \
 && git checkout -q FETCH_HEAD \
 && test "$(git rev-parse HEAD)" = "$SEEDVR2_COMMIT" \
 && grep -q 'Apache License' LICENSE \
 && cmp src/models/dit_3b/na.py src/models/dit_7b/na.py \
 && test "$(grep -c '^from \.\.models\.dit_3b import na$' src/core/infer.py)" = 1 \
 && sed -i 's/^from \.\.models\.dit_3b import na$/from ..models.dit_7b import na/' src/core/infer.py \
 && mkdir -p /out/src/models /out/src/utils \
 && cp -r LICENSE configs_7b /out/ \
 && cp -r src/__init__.py src/common src/core src/data src/optimization /out/src/ \
 && cp -r src/models/dit_7b src/models/video_vae_v3 /out/src/models/ \
 && cp src/utils/__init__.py src/utils/constants.py src/utils/debug.py /out/src/utils/ \
 && rm /out/src/optimization/gguf_dequant.py /out/src/optimization/gguf_ops.py \
 && test -f /out/src/core/alpha_upscaling.py \
 && cp /tmp/replacements/alpha_upscaling.py /out/src/core/ \
 && cp /tmp/replacements/color_fix.py /tmp/replacements/model_registry.py /out/src/utils/ \
 && ! grep -rq 'models\.dit_3b' /out/src \
 && printf '%s\n' \
      "SeedVR2 inference code from https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler, commit $SEEDVR2_COMMIT (Apache-2.0, LICENSE), a port of ByteDance's SeedVR2" \
      "left out: the ComfyUI nodes, the command line, downloads, GGUF, the 3B model, the embeddings and the colour fix" \
      "changed: src/core/infer.py imports na from dit_7b; src/core/alpha_upscaling.py, src/utils/color_fix.py and src/utils/model_registry.py are replaced" \
      > /out/SOURCE

FROM ${CUDA_IMAGE}

# uv installs a pinned Python and the locked packages; its image by the index digest GHCR answered on 16 Nov 2026.
COPY --from=ghcr.io/astral-sh/uv:0.13.8@sha256:5cc1805e2426484abca4ad46ea783bab281fdb225fd82d8ce6d66a81254bac85 /uv /usr/local/bin/uv

# No cache in a layer; nothing in the image reaches Hugging Face: the weights come only from a mounted share.
ENV UV_NO_CACHE=1 \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PYTHON_PREFERENCE=only-managed \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1

# The job host talks to Blob over TLS, for which .NET loads the system's OpenSSL 3 and trusts its CA bundle. The CUDA base
# image should have both, from the ca-certificates it installs for its package keys; the build stops with a sentence if
# either is missing, so a new base digest cannot take them away unnoticed.
RUN if ! ldconfig -p | grep -q 'libssl\.so\.3'; then echo "The base image has no libssl.so.3, which the job host needs for Blob over TLS." >&2; exit 1; fi \
 && if [ ! -s /etc/ssl/certs/ca-certificates.crt ]; then echo "The base image has no CA bundle, which the job host needs to trust Blob." >&2; exit 1; fi

# The base environment is the interpreter's own site-packages, not a venv: a runner's venv with
# --system-site-packages sees it, so torch and its CUDA libraries (about 3 GB) are in the image once.
# The paths under /opt/media-studio-gpu are a contract with the private top layer (its runners and venv paths).
COPY base/requirements.lock /opt/media-studio-gpu/base/requirements.lock
RUN uv python install 3.12.13 \
 && ln -s "$(uv python find 3.12.13)" /usr/local/bin/python3 \
 && uv pip install --python /usr/local/bin/python3 --system --break-system-packages --require-hashes --only-binary :all: \
      -r /opt/media-studio-gpu/base/requirements.lock

# FLUX 3 Image Klein's packages, each with its hash and without resolving (--no-deps): the lock is complete over the
# base. The check proves at build time what was read only in the source: diffusers 0.43.0 has the distilled FLUX 3
# blocks, transformers has the classes they import, and the prompt upsampler's block can be removed. No weights are
# needed for that. peft is there for Diffusers' LoRA loader (B-380): check.py imports it and reads two tiny made-up
# LoRA files in both key layouts through Flux3LoraLoaderMixin.lora_state_dict.
COPY runners/flux3klein/requirements.lock /opt/media-studio-gpu/runners/flux3klein/requirements.lock
COPY runners/flux3klein/check.py /tmp/flux3klein-check.py
RUN uv venv --python /usr/local/bin/python3 --system-site-packages /opt/media-studio-gpu/runners/flux3klein/.venv \
 && uv pip install --python /opt/media-studio-gpu/runners/flux3klein/.venv/bin/python --require-hashes --no-deps --only-binary :all: \
      -r /opt/media-studio-gpu/runners/flux3klein/requirements.lock \
 && /opt/media-studio-gpu/runners/flux3klein/.venv/bin/python -c "import torchvision; from diffusers.modular_pipelines import Flux3DistilledAutoBlocks; blocks = Flux3DistilledAutoBlocks(); blocks.sub_blocks.pop('prompt_upsampler'); print('flux3klein blocks', list(blocks.sub_blocks), 'torchvision', torchvision.__version__)" \
 && /opt/media-studio-gpu/runners/flux3klein/.venv/bin/python /tmp/flux3klein-check.py \
 && rm /tmp/flux3klein-check.py

# SeedVR2 for the flux3klein venv (B-784): the source stage's folder, not installed as a package (its top package is `src`), so only a runner that puts the
# folder on sys.path sees it and no other runner of the venv does. check.py imports every module and builds the 7B models on the meta device.
COPY --from=seedvr2-source /out/ /opt/media-studio-gpu-base/seedvr2/
COPY runners/seedvr2/check.py /tmp/seedvr2-check.py
RUN /opt/media-studio-gpu/runners/flux3klein/.venv/bin/python /tmp/seedvr2-check.py /opt/media-studio-gpu-base/seedvr2 \
 && rm /tmp/seedvr2-check.py

# LTX-2.5's runner in a venv of its own, not over the base: LTX-2 is developed on a newer torch than the base's 2.10.0,
# and PyPI's torch 2.13.0 is built for CUDA 13.0, which the A100 hosts' driver 580 supports. The lock first, each
# package with its hash; then ltx-core and ltx-pipelines from the commit above, without an index and with the locked
# uv-build as their build backend. The check imports both pipelines, the decoder's backends, the blocks the runner
# builds again or passes on, comfy-kitchen and the ltx-core types an int8 policy builds on, which needs no GPU and no
# weights, and prints the versions a run will use. It stops when natten or its CUDA kernels (libnatten) cannot be
# imported, which needs no GPU either: without them the diffusion decoder falls back to Triton, which is slower.
# Triton compiles a small C module against Python's headers the first time a kernel runs, and torch 2.13.0 routes plain
# tensor operations through Triton kernels, so a run needs gcc and the C library's headers: a first run failed without
# them at the text encoder. Ubuntu's packages of the base image's release, not pinned further. The check builds
# compiler_check.c with Triton's own build step, as a run will.
RUN apt-get update \
 && apt-get install -y --no-install-recommends gcc libc6-dev \
 && rm -rf /var/lib/apt/lists/*
COPY runners/ltx25/requirements.lock /opt/media-studio-gpu/runners/ltx25/requirements.lock
COPY runners/ltx25/compiler_check.c /tmp/ltx/compiler_check.c
COPY --from=ltx-source /src/LTX-2/packages/ltx-core /tmp/ltx/ltx-core
COPY --from=ltx-source /src/LTX-2/packages/ltx-pipelines /tmp/ltx/ltx-pipelines
RUN uv venv --python /usr/local/bin/python3 /opt/media-studio-gpu/runners/ltx25/.venv \
 && uv pip install --python /opt/media-studio-gpu/runners/ltx25/.venv/bin/python --require-hashes --no-deps --only-binary :all: \
      -r /opt/media-studio-gpu/runners/ltx25/requirements.lock \
 && uv pip install --python /opt/media-studio-gpu/runners/ltx25/.venv/bin/python --no-deps --no-index --no-build-isolation \
      /tmp/ltx/ltx-core /tmp/ltx/ltx-pipelines \
 && /opt/media-studio-gpu/runners/ltx25/.venv/bin/python -c "from pathlib import Path; from triton.runtime.build import compile_module_from_src; compile_module_from_src(Path('/tmp/ltx/compiler_check.c').read_text(), 'compiler_check'); print('ltx25 compiler ok')" \
 && rm -rf /tmp/ltx /root/.triton \
 && /opt/media-studio-gpu/runners/ltx25/.venv/bin/python -c "import torch, transformers, triton, comfy_kitchen; from comfy_kitchen.tensor import TensorWiseINT8Layout; from ltx_core.quantization.policy import QuantizationPolicy, compose_quantization; from ltx_core.loader.units import FuseRule; from ltx_core.loader.sd_ops import SDOps; from ltx_core.loader.module_ops import ModuleOps; from ltx_core.model.transformer import LTXV_MODEL_COMFY_RENAMING_MAP; from ltx_core.text_encoders.gemma import GemmaTextEncoderConfigurator, get_gemma_ops, resolve_gemma_weight_paths; from ltx_core.loader.simple_builder import SimpleBuilder; from ltx_pipelines.utils.blocks import PromptEncoder; from ltx_pipelines.dfr_pipeline import DFRPipeline; from ltx_pipelines.distilled import DistilledPipeline; from ltx_pipelines.utils.media_io import encode_video; from ltx_pipelines.utils.blocks import DiffusionStage; from ltx_pipelines.utils.samplers import euler_denoising_loop; from ltx_pipelines.utils.helpers import cleanup_memory; from ltx_pipelines.dfr_helpers.ops import DETAILING_LORA_STRENGTH; from ltx_core.loader.registry import ModelRegistry; from ltx_core.loader.placement import NO_RETENTION, Placement, RetentionPolicy; from ltx_core.model.video_vae.transformer import natten_available; from ltx_core.model.video_vae.transformer.fallback_na import triton_na_available; import natten; assert natten_available() and natten.HAS_LIBNATTEN, 'natten or libnatten cannot be imported'; print('ltx25 torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__, 'triton', triton.__version__, 'natten', natten_available(), 'libnatten', natten.HAS_LIBNATTEN, natten.__version__, 'comfy_kitchen', comfy_kitchen.__file__)"

# Sol-Attn for the LTX-2.5 venv (B-342): the package is built from NVIDIA's commit (setuptools from the lock, no build
# isolation, no index, no dependencies: its packages are in the lock) and installed beside ltx-core. Its CuTe DSL kernels
# need CUTLASS Python (nvidia-cutlass-dsl), which is not in this image: its licence forbids redistribution and this image
# is public (B-659). The private layer installs it from runners/ltx25/cutlass.requirements.lock, which this image carries
# at /opt/media-studio-gpu-base/, and checks there what needs it: the imports of the SM100 and SM120 kernels and a CuTe
# tensor. Until then sol-attn would take its slow Triton fallback, which the private runner refuses. The check here proves
# what needs neither CUTLASS nor a GPU: the package, the CUDA driver bindings and tvm_ffi (cutlass imports it only on the
# first call and does not declare it) import, the package has a CuTe kernel for SM89, SM90, SM100, SM103 and SM120, and
# cutlass is not importable.
# The repository has no LICENSE file; its
# README states Apache-2.0 for the code, so the image keeps that statement, the package's third-party notices and the
# commit under /opt/media-studio-gpu-base/sol-attn/.
COPY --from=sol-source /src/Sana/techniques/sparse_backends /tmp/sol/sparse_backends
COPY --from=sol-source /src/Sana/README.md /src/Sana/SOURCE /tmp/sol/
RUN uv pip install --python /opt/media-studio-gpu/runners/ltx25/.venv/bin/python --no-deps --no-index --no-build-isolation \
      /tmp/sol/sparse_backends \
 && mkdir -p /opt/media-studio-gpu-base/sol-attn \
 && cp /tmp/sol/sparse_backends/sol_attn/THIRD_PARTY_NOTICES.md /tmp/sol/sparse_backends/sol_attn/sm100/LICENSE.flash-attention /opt/media-studio-gpu-base/sol-attn/ \
 && sed -n '/^## .* License$/,$p' /tmp/sol/README.md > /opt/media-studio-gpu-base/sol-attn/LICENSE-STATEMENT.md \
 && test -s /opt/media-studio-gpu-base/sol-attn/LICENSE-STATEMENT.md \
 && cp /tmp/sol/SOURCE /opt/media-studio-gpu-base/sol-attn/SOURCE \
 && rm -rf /tmp/sol \
 && /opt/media-studio-gpu/runners/ltx25/.venv/bin/python -c "import importlib.metadata as m, importlib.util as u, torch, cuda.bindings.driver, tvm_ffi; import sol_attn, sol_attn.sm89, sol_attn.sm90; from sol_attn.interface import _backend_for_arch; assert u.find_spec('cutlass') is None, 'CUTLASS Python is in the public image'; backends = {arch: _backend_for_arch(arch, cute_available=True) for arch in ((8, 9), (9, 0), (10, 0), (10, 3), (12, 0))}; assert all(name.startswith('cute_') for name in backends.values()), backends; print('ltx25 sol-attn', m.version('sol-attn'), 'without cutlass-dsl', 'cuda-bindings', m.version('cuda-bindings'), 'apache-tvm-ffi', m.version('apache-tvm-ffi'), backends)"

# ltx-kernels for the LTX-2.5 venv (B-659): the wheel of the builder stage, for transformer files in NVFP4. No index and no
# dependencies: torch and triton are the lock's, and the declared nvidia-cutlass-dsl stays out (it is not needed without
# ltx_kernels.vae, and its licence forbids redistribution). ltx_kernels_check.py imports the package, the NVFP4 extension
# and ltx-core's policy for such files, and stops if the wheel would change the diffusion decoder of today's clips. The
# kernels themselves need a Blackwell GPU, so only a run on one proves them. Licences and SOURCE as for Sol-Attn.
COPY --from=ltx-kernels-builder /wheels/ /tmp/ltx-kernels/
COPY --from=ltx-kernels-source /out/ltx-kernels/ /opt/media-studio-gpu-base/ltx-kernels/
COPY runners/ltx25/ltx_kernels_check.py /tmp/ltx-kernels/check.py
RUN uv pip install --python /opt/media-studio-gpu/runners/ltx25/.venv/bin/python --no-deps --no-index /tmp/ltx-kernels/*.whl \
 && /opt/media-studio-gpu/runners/ltx25/.venv/bin/python /tmp/ltx-kernels/check.py \
 && rm -rf /tmp/ltx-kernels

# The second environment of FLUX 3 Image Klein (B-654), for BFL's INT8 ConvRot file: the pinned main branch of Diffusers with comfy-kitchen on a torch of its
# own (2.13.0 for CUDA 13.0, as in the LTX-2.5 venv above), so the flux3klein venv, whose stills are proven, stays as it is. The lock first, then Diffusers from
# the commit, without an index and with the locked setuptools as its build backend. check.py sends one made-up layer through Diffusers' INT8 path on the CPU.
# comfy-kitchen is Apache-2.0 (its LICENSE and NOTICE are in the wheel, so in the venv); ComfyUI, which is GPL-3.0, is not here. No CUTLASS Python.
COPY runners/flux3klein-fast/requirements.lock /opt/media-studio-gpu/runners/flux3klein-fast/requirements.lock
COPY runners/flux3klein-fast/check.py /tmp/flux3klein-fast/check.py
COPY --from=diffusers-source /out/ /tmp/flux3klein-fast/diffusers/
RUN fast_venv=/opt/media-studio-gpu/runners/flux3klein-fast/.venv \
 && uv venv --python /usr/local/bin/python3 "$fast_venv" \
 && uv pip install --python "$fast_venv/bin/python" --require-hashes --no-deps --only-binary :all: \
      -r /opt/media-studio-gpu/runners/flux3klein-fast/requirements.lock \
 && uv pip install --python "$fast_venv/bin/python" --no-deps --no-index --no-build-isolation /tmp/flux3klein-fast/diffusers \
 && "$fast_venv/bin/python" /tmp/flux3klein-fast/check.py \
 && rm -rf /tmp/flux3klein-fast

# The LoRA trainer's venv (B-362): ltx-trainer 1.6.2 and the packages it adds to the LTX-2.5 venv (peft, optimum-quanto,
# bitsandbytes, wandb and the rest of requirements.in), over that venv's packages. Not a second torch (several GB in an
# image that is pulled over Wi-Fi and at the start of every Azure run) and not packages added to the clip runner's venv
# (that would change the environment of every clip): the venv has a file ltx25.pth that puts the LTX-2.5 venv's
# site-packages on its path, so torch, transformers, ltx-core and ltx-pipelines are those files, once. The lock is
# resolved with ltx25's lock as constraints and holds none of its packages. hatchling, the build backend of ltx-trainer
# (its pyproject.toml), is in the lock, so the trainer builds from the pinned commit without an index and an unpinned
# build environment, as ltx-core does; the pth is written first, as hatchling needs `packaging` from the LTX-2.5 venv.
# torchcodec and the captioning packages are not installed, requirements.in says why. check.py (a file, not a line)
# stops the build if one of ltx25's packages is another file or in the new venv too, if the trainer does not import, or
# if its own config model does not take a small video-only LoRA config. The listing of the LTX-2.5 venv's files (names
# and sizes) is hashed before and after: the stage must not change it. The trainer's kernels (bitsandbytes, quanto) on a
# GPU are proven by a run on one. The licence (Apache-2.0), as for Sol-Attn, is kept under /opt/media-studio-gpu-base/.
COPY runners/ltxtrain/requirements.lock /opt/media-studio-gpu/runners/ltxtrain/requirements.lock
COPY runners/ltxtrain/check.py /tmp/ltxtrain/check.py
COPY --from=ltx-source /src/LTX-2/packages/ltx-trainer /tmp/ltxtrain/ltx-trainer
COPY --from=ltx-source /src/LTX-2/LICENSE /src/LTX-2/SOURCE /tmp/ltxtrain/
RUN ltx25_site=/opt/media-studio-gpu/runners/ltx25/.venv/lib/python3.12/site-packages \
 && ltxtrain_venv=/opt/media-studio-gpu/runners/ltxtrain/.venv \
 && before="$(find "$ltx25_site" -type f -printf '%P\t%s\n' | LC_ALL=C sort | sha256sum)" \
 && uv venv --python /usr/local/bin/python3 "$ltxtrain_venv" \
 && printf '%s\n' "$ltx25_site" > "$ltxtrain_venv/lib/python3.12/site-packages/ltx25.pth" \
 && uv pip install --python "$ltxtrain_venv/bin/python" --require-hashes --no-deps --only-binary :all: \
      -r /opt/media-studio-gpu/runners/ltxtrain/requirements.lock \
 && uv pip install --python "$ltxtrain_venv/bin/python" --no-deps --no-index --no-build-isolation \
      /tmp/ltxtrain/ltx-trainer \
 && mkdir -p /opt/media-studio-gpu-base/ltx-trainer \
 && cp /tmp/ltxtrain/LICENSE /tmp/ltxtrain/SOURCE /opt/media-studio-gpu-base/ltx-trainer/ \
 && test -s /opt/media-studio-gpu-base/ltx-trainer/LICENSE \
 && "$ltxtrain_venv/bin/python" /tmp/ltxtrain/check.py "$ltx25_site" \
 && after="$(find "$ltx25_site" -type f -printf '%P\t%s\n' | LC_ALL=C sort | sha256sum)" \
 && if [ "$before" != "$after" ]; then echo "The ltxtrain stage changed the files of the ltx25 venv: $before != $after" >&2; exit 1; fi \
 && echo "ltx25 site-packages listing unchanged: $after" \
 && rm -rf /tmp/ltxtrain

# The Klein LoRA trainer's venv (B-382): Diffusers' script train_dreambooth_lora_flux3_klein.py, copied in at a pinned
# commit (runners/flux3train, with its Apache-2.0 LICENSE and a SOURCE note; its one change is the check_min_version line,
# which asks for the unreleased 0.44.0.dev0 and reads the installed 0.43.0 here), and the packages it adds to the flux3klein
# venv (bitsandbytes; requirements.in says what is left out and why). The venv has no packages of its own beyond that:
# a file flux3klein.pth puts the flux3klein venv's site-packages on its path (diffusers, transformers, accelerate, peft,
# torchvision) and --system-site-packages gives it the base environment's torch 2.10.0, the way flux3klein sees it, so
# nothing is installed twice, and nothing is added to the Klein runner's venv (that would change the environment of
# every still). check.py stops the build if one of those packages is another file than the flux3klein venv's or is
# installed in both venvs, if the script's --help or its argument parser on the options of our recipe fails (the script is
# run on the CPU, nothing is started), or if bitsandbytes does not import. The listing of the flux3klein venv's files (names
# and sizes) is hashed before and after: the stage must not change it. What no GPU shows (bitsandbytes' kernels on
# sm_120, the training itself) is left to a run on one.
COPY runners/flux3train/requirements.lock /opt/media-studio-gpu/runners/flux3train/requirements.lock
COPY runners/flux3train/check.py /tmp/flux3train/check.py
COPY runners/flux3train/train_dreambooth_lora_flux3_klein.py runners/flux3train/LICENSE runners/flux3train/SOURCE /opt/media-studio-gpu-base/flux3train/
RUN flux3klein_site=/opt/media-studio-gpu/runners/flux3klein/.venv/lib/python3.12/site-packages \
 && flux3train_venv=/opt/media-studio-gpu/runners/flux3train/.venv \
 && before="$(find "$flux3klein_site" -type f -printf '%P\t%s\n' | LC_ALL=C sort | sha256sum)" \
 && uv venv --python /usr/local/bin/python3 --system-site-packages "$flux3train_venv" \
 && printf '%s\n' "$flux3klein_site" > "$flux3train_venv/lib/python3.12/site-packages/flux3klein.pth" \
 && uv pip install --python "$flux3train_venv/bin/python" --require-hashes --no-deps --only-binary :all: \
      -r /opt/media-studio-gpu/runners/flux3train/requirements.lock \
 && test -s /opt/media-studio-gpu-base/flux3train/LICENSE \
 && "$flux3train_venv/bin/python" /tmp/flux3train/check.py "$flux3klein_site" /opt/media-studio-gpu-base/flux3train/train_dreambooth_lora_flux3_klein.py \
 && after="$(find "$flux3klein_site" -type f -printf '%P\t%s\n' | LC_ALL=C sort | sha256sum)" \
 && if [ "$before" != "$after" ]; then echo "The flux3train stage changed the files of the flux3klein venv: $before != $after" >&2; exit 1; fi \
 && echo "flux3klein site-packages listing unchanged: $after" \
 && rm -rf /tmp/flux3train

# Blender's runner (bpy 5.3.1, Blender as a Python module; Cycles renders .blend scenes on the GPU) in a venv of its own:
# the bpy wheel is built for CPython 3.13 only, so the venv is made on a Python 3.13 that uv installs next to the base's
# 3.12 (same /opt/python, same way), not on /usr/local/bin/python3, and without --system-site-packages: bpy brings its own
# libraries, Cycles kernels (sm_120 for Blackwell, OptiX), OpenImageDenoise and Rigify, and needs numpy 2.2 or newer, which
# the base's packages do not give. Cycles loads the driver's libcuda at run time, so no CUDA toolkit is needed.
# 3.13.18 is the newest 3.13 patch that uv 0.13.8 lists (uv python list --all-versions, 19 Dec 2026).
# UV_EXTRA_INDEX_URL is set for the install step only: 5.3 is outside PyPI's LTS window, so PyPI may drop 5.3.1, and the
# lock was made against this index too; the hash in the lock is checked either way.
# The shared libraries bpy needs that the base image does not have: the X11 ones of its __init__.so (libX11, libXi,
# libXrender, libXfixes) and libxkbcommon, and those that importing bpy loads at run time (libSM first, the build said
# so; libICE, libXext, libXt, libXxf86vm, libGL and libEGL with it, as Blender's Linux build lists them). The list is the
# one of the 4.5 build; the 5.3.1 wheel's import was checked outside the image only, so a missing library shows in the build.
# The skills tree (28 skills, their scripts and the licence, with a SOURCE line naming the commit) is copied before the
# check, which counts 28 SKILL.md and 45 tool files. The check imports bpy, enables Cycles and Rigify, requires its CUDA and
# OptiX backends and the sm_120 kernel file, which needs no GPU.
COPY runners/blender/requirements.lock /opt/media-studio-gpu/runners/blender/requirements.lock
COPY runners/blender/check.py /tmp/blender-check.py
COPY --from=blender-skills-source /out/ /opt/media-studio-gpu/blender-skills/
RUN apt-get update \
 && apt-get install -y --no-install-recommends libx11-6 libxi6 libxrender1 libxfixes3 libxkbcommon0 \
      libsm6 libice6 libxext6 libxt6 libxxf86vm1 libgl1 libegl1 \
 && rm -rf /var/lib/apt/lists/* \
 && uv python install 3.13.18 \
 && uv venv --python 3.13.18 /opt/media-studio-gpu/runners/blender/.venv \
 && UV_EXTRA_INDEX_URL=https://download.blender.org/pypi/ \
    uv pip install --python /opt/media-studio-gpu/runners/blender/.venv/bin/python --require-hashes --no-deps --only-binary :all: \
      -r /opt/media-studio-gpu/runners/blender/requirements.lock \
 && /opt/media-studio-gpu/runners/blender/.venv/bin/python /tmp/blender-check.py /opt/media-studio-gpu/blender-skills \
 && rm /tmp/blender-check.py

# The mesh runner's venv (B-621, TRELLIS.2-4B, a mesh from a picture), over the base environment like flux3klein
# (--system-site-packages: torch 2.10.0 for CUDA 12.8 and Triton 3.6.0 once, no torch of its own). The lock first, each
# package with its hash; then the three wheels of the builder stage (o-voxel, CuMesh, FlexGEMM, built for sm_120), without
# an index and without dependencies. trellis2/ has no setup.py: it is a copied folder under
# /opt/media-studio-gpu-base/trellis2/ with its licences and SOURCE, and the venv's file trellis2.pth puts that folder on
# its path, so `import trellis2` works in the venv's interpreter and nowhere else. nvdiffrast and nvdiffrec are not in
# the image (non-commercial); trellis2's texturing pipeline and renderers, which import them, are not used by the runner.
# check.py imports the pipeline and the extensions, runs the patched DINOv3 conditioner on a tiny model, makes a mesh with
# the CPU route and stops if nvdiffrast imports; what needs a GPU (the kernels on sm_120) is left to a run on the box.
# The listing of the base environment's files (names and sizes) is hashed before and after: the stage must not change it.
COPY runners/mesh3d/requirements.lock /opt/media-studio-gpu/runners/mesh3d/requirements.lock
COPY runners/mesh3d/check.py /tmp/mesh3d/check.py
COPY --from=mesh3d-builder /wheels/ /tmp/mesh3d/wheels/
COPY --from=mesh3d-source /out/trellis2/ /opt/media-studio-gpu-base/trellis2/
RUN base_site="$(/usr/local/bin/python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')" \
 && mesh3d_venv=/opt/media-studio-gpu/runners/mesh3d/.venv \
 && before="$(find "$base_site" -type f -printf '%P\t%s\n' | LC_ALL=C sort | sha256sum)" \
 && uv venv --python /usr/local/bin/python3 --system-site-packages "$mesh3d_venv" \
 && printf '%s\n' /opt/media-studio-gpu-base/trellis2 > "$mesh3d_venv/lib/python3.12/site-packages/trellis2.pth" \
 && uv pip install --python "$mesh3d_venv/bin/python" --require-hashes --no-deps --only-binary :all: \
      -r /opt/media-studio-gpu/runners/mesh3d/requirements.lock \
 && uv pip install --python "$mesh3d_venv/bin/python" --no-deps --no-index /tmp/mesh3d/wheels/*.whl \
 && test -s /opt/media-studio-gpu-base/trellis2/LICENSE \
 && "$mesh3d_venv/bin/python" /tmp/mesh3d/check.py /opt/media-studio-gpu-base/trellis2 "$base_site" \
 && after="$(find "$base_site" -type f -printf '%P\t%s\n' | LC_ALL=C sort | sha256sum)" \
 && if [ "$before" != "$after" ]; then echo "The mesh3d stage changed the files of the base environment: $before != $after" >&2; exit 1; fi \
 && echo "base site-packages listing unchanged: $after" \
 && rm -rf /tmp/mesh3d

# No environment of this public image may hold CUTLASS Python, whose licence forbids redistribution (B-659).
RUN found="$(find /opt -iname 'nvidia_cutlass_dsl*' -print -quit)" \
 && if [ -n "$found" ]; then echo "The licence of nvidia-cutlass-dsl forbids to publish it, and it is in the image: $found" >&2; exit 1; fi

# The locks again at a fixed path, so a check in an image built on this one can compare installed versions with them,
# and the commit of this repository the image was built from (last, so a new commit does not rebuild the layers above).
ARG BASE_COMMIT=unknown
COPY base/requirements.lock /opt/media-studio-gpu-base/base.requirements.lock
COPY runners/flux3klein/requirements.lock /opt/media-studio-gpu-base/flux3klein.requirements.lock
COPY runners/flux3klein-fast/requirements.lock /opt/media-studio-gpu-base/flux3klein-fast.requirements.lock
COPY runners/ltx25/requirements.lock /opt/media-studio-gpu-base/ltx25.requirements.lock
# Names and hashes only: the private layer installs these packages (see Sol-Attn above).
COPY runners/ltx25/cutlass.requirements.lock /opt/media-studio-gpu-base/ltx25-cutlass.requirements.lock
COPY runners/ltxtrain/requirements.lock /opt/media-studio-gpu-base/ltxtrain.requirements.lock
COPY runners/flux3train/requirements.lock /opt/media-studio-gpu-base/flux3train.requirements.lock
COPY runners/blender/requirements.lock /opt/media-studio-gpu-base/blender.requirements.lock
COPY runners/mesh3d/requirements.lock /opt/media-studio-gpu-base/mesh3d.requirements.lock
RUN echo "$BASE_COMMIT" > /opt/media-studio-gpu-base/REVISION

LABEL org.opencontainers.image.title="media-studio-gpu-base" \
      org.opencontainers.image.description="CUDA 12.8, Python 3.12 and the locked packages of the FLUX 3 Klein, LTX-2.5, Blender and TRELLIS.2 mesh runners and the LTX-2.5 and FLUX 3 Klein LoRA trainers. No weights." \
      org.opencontainers.image.source="https://github.com/alsami/media-studio-gpu-base" \
      org.opencontainers.image.revision="$BASE_COMMIT"
