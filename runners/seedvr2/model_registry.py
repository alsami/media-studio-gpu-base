"""Replaces the port's src/utils/model_registry.py, which also lists downloads and the 3B classes: the image has no
network, no download code and no 3B model, and the port's config loader only asks for these classes by name."""

from ..models.dit_7b.nadit import NaDiT
from ..models.video_vae_v3.modules.attn_video_vae import VideoAutoencoderKLWrapper

MODEL_CLASSES = {
    "dit_7b.nadit": NaDiT,
    "video_vae_v3.modules.attn_video_vae": VideoAutoencoderKLWrapper,
}
