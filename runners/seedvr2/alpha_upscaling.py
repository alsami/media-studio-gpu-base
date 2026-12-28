"""Replaces the port's src/core/alpha_upscaling.py, which needs OpenCV: a caller of this image gives the port pictures
without an alpha channel."""


def process_alpha_for_batch(*args, **kwargs):
    raise RuntimeError("Alpha upscaling is not in this image: give the port pictures without transparency.")
