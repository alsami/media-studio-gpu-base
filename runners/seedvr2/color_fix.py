"""Replaces the port's src/utils/color_fix.py, which is not shipped: it carries the function names of a colour fix that
comes from a non-commercial project and names no source. The port only calls these when its `color_correction` is not
"none", so a caller runs the port with "none" and corrects the colours with its own code afterwards."""


def _missing(*args, **kwargs):
    raise RuntimeError("The port's colour correction is not in this image: run it with color_correction='none'.")


lab_color_transfer = _missing
wavelet_adaptive_color_correction = _missing
hsv_saturation_histogram_match = _missing
wavelet_reconstruction = _missing
adaptive_instance_normalization = _missing
