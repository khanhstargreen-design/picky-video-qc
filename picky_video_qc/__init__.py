"""picky-video-qc: Forensic anti-AI-slop quality control for rendered videos."""

from .cli import PROFILES, run_qc
from .core import (
    assert_clean_tts_text,
    check_visual_diversity,
    find_binary,
    master_studio_voice,
    normalize_vi_tts,
    smoothstep,
    subpixel_ken_burns,
    validate_frame_exposure,
)

__version__ = "0.1.0"
__all__ = [
    "__version__",
    "PROFILES",
    "run_qc",
    "assert_clean_tts_text",
    "check_visual_diversity",
    "find_binary",
    "master_studio_voice",
    "normalize_vi_tts",
    "smoothstep",
    "subpixel_ken_burns",
    "validate_frame_exposure",
]
