## Project

The public base image of Media Studio's GPU job (`ghcr.io/alsami/media-studio-gpu-base`). Start with [README.md](README.md). There is no application code here: a Dockerfile, locks and a workflow. The private repository pins the built image by digest and adds its own layer. The runners have one venv each under `/opt/media-studio-gpu/runners/<runner>/.venv` (`flux3klein`, `flux3klein-fast`, `ltx25`, `blender`, `ltxtrain`, `flux3train`, `mesh3d`); those paths are a contract with the private layer, so do not rename them.

## Rules

- **The locks are the source of truth** for the public packages. Change a `.in` file and regenerate its lock with the command in the lock's header; never edit hashes by hand, except where the header says a line was added by hand.
- **No secrets, no weights, no private code, no names of cloud resources.** The image must be safe to publish.
- **Nothing with a non-commercial licence enters the image**: never nvdiffrast or nvdiffrec (NVIDIA, research or evaluation only), which TRELLIS.2 uses for UV textures and its renderers, and no other code under such a licence (CuMesh is built without its cubvh submodule for that reason). A runner that needs one of them gets another way.
- A build-time check belongs here only if it needs public packages alone. Anything that imports the private repository's code stays in its repository.
- Docs describe what the build does, not what was planned.
- Do not run Docker builds on a development machine for this repository's sake; the pull request's build is the check.

## Commits and pull requests

- One commit per change, a change being one thing that can be understood and reverted on its own.
- Every message starts with a prefix and a colon: `build:`, `ci:`, `docs:`, `chore:`, `fix:`.
- **The title of a pull request starts with the same prefixes** (the owner, 29 Dec 2026): the prefix of its main change, for example `docs: the title of a pull request has a prefix`.
- **Every change goes through a pull request that the owner merges.** Never push to `main`. A pull request that changes the image or its workflow builds the image without pushing; wait for it to be green. A change of the documentation alone builds nothing.
- After the merge, the run on `main` pushes the image and prints its digest in the job summary. The private repository takes it from there.
