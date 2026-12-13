"""Build check of the Blender venv: bpy imports on the CPU, Cycles is there with its CUDA and OptiX backends and with
the kernel for Blackwell (sm_120). Needs no GPU: a device is only looked for when a render starts."""
import pathlib
import sys

import bpy
import _cycles

# The Cycles add-on is part of the wheel; enabling it is what a runner does before it sets the device.
bpy.ops.preferences.addon_enable(module="cycles")
import cycles

lib = pathlib.Path(cycles.__file__).parent / "lib"
for name in ("kernel_sm_120.cubin.zst", "kernel_optix.ptx.zst"):
    assert (lib / name).is_file(), f"Cycles has no {name} in {lib}"

device_types = {item[0] for item in bpy.context.preferences.addons["cycles"].preferences.get_device_types(bpy.context)}
assert {"CUDA", "OPTIX"} <= device_types, device_types
assert isinstance(_cycles.available_devices("CUDA"), (list, tuple)), "_cycles cannot list CUDA devices"

print("blender venv ok: bpy", bpy.app.version_string, "python", sys.version.split()[0], "cycles device types", sorted(device_types))
