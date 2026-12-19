"""Build check of the Blender venv: bpy 5.3.1 imports on the CPU on CPython 3.13 with numpy 2.x, Cycles is there with its
CUDA and OptiX backends and with the kernel for Blackwell (sm_120), the asset files and add-ons the Blender Skills' tools
need exist, and the skills tree copied from the source stage is complete. Needs no GPU: a device is only looked for when a
render starts. The one optional argument is the folder of the skills tree (default: where the image has it)."""
import pathlib
import sys

import bpy
import _cycles
import numpy

skills = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "/opt/media-studio-gpu/blender-skills")

assert tuple(bpy.app.version) == (5, 3, 1), bpy.app.version_string
assert sys.version_info[:2] == (3, 13), sys.version
assert int(numpy.__version__.split(".")[0]) >= 2, numpy.__version__
assert bpy.app.build_options.fluid, "this bpy has no fluid simulation"
assert bpy.app.build_options.codec_ffmpeg, "this bpy has no FFmpeg codecs"
assert bpy.context.preferences.filepaths.use_scripts_auto_execute is False, "auto-execution of scripts is on"

# Two of the skills' tools append node groups from these files.
nodes = pathlib.Path(bpy.utils.system_resource("DATAFILES")) / "assets" / "nodes"
for name in ("procedural_hair_node_assets.blend", "geometry_nodes_dynamics_assets.blend"):
    assert (nodes / name).is_file(), f"the wheel has no {name} in {nodes}"

# The Cycles add-on is part of the wheel; enabling it is what a runner does before it sets the device.
bpy.ops.preferences.addon_enable(module="cycles")
import cycles

lib = pathlib.Path(cycles.__file__).parent / "lib"
for name in ("kernel_sm_120.cubin.zst", "kernel_optix.ptx.zst"):
    assert (lib / name).is_file(), f"Cycles has no {name} in {lib}"

device_types = {item[0] for item in bpy.context.preferences.addons["cycles"].preferences.get_device_types(bpy.context)}
assert {"CUDA", "OPTIX"} <= device_types, device_types
assert isinstance(_cycles.available_devices("CUDA"), (list, tuple)), "_cycles cannot list CUDA devices"

bpy.ops.preferences.addon_enable(module="rigify")
assert "rigify" in bpy.context.preferences.addons, "Rigify did not enable"

# The skills tree: 28 skills, and the tools are the scripts that do not start with an underscore, minus the runner of the
# upstream binary and track_camera (it works in a live Clip Editor only), the catalog of run_in_blender.py.
assert (skills / "SOURCE").read_text().startswith("blender-skills from https://github.com/EL4CTEO/blender-skills, commit "), "no SOURCE line"
assert (skills / "LICENSE").stat().st_size > 0, "no LICENSE"
skill_files = list((skills / "skills").glob("*/SKILL.md"))
assert len(skill_files) == 28, f"{len(skill_files)} SKILL.md under {skills}"
tools = [p for p in (skills / "skills").glob("*/scripts/*.py") if not p.name.startswith("_") and p.stem not in ("run_in_blender", "track_camera")]
assert len(tools) == 45, f"{len(tools)} tool files under {skills}"

print("blender venv ok: bpy", bpy.app.version_string, "python", sys.version.split()[0], "numpy", numpy.__version__,
      "cycles device types", sorted(device_types), "skills", len(skill_files), "tools", len(tools))
