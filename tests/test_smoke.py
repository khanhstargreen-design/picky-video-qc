"""Smoke tests for picky-video-qc (runs with core deps only, no ML required)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from PIL import Image

from picky_video_qc import (
    PROFILES,
    assert_clean_tts_text,
    check_visual_diversity,
    find_binary,
    normalize_vi_tts,
    run_qc,
    smoothstep,
    subpixel_ken_burns,
    validate_frame_exposure,
)


def test_normalize_and_assert_vi_tts() -> None:
    sample = "Nam 1966 tai California, thu nghiem 76% va ky giay A4 voi 450V."
    norm = normalize_vi_tts(sample)
    assert assert_clean_tts_text(norm) == []


def test_smoothstep_and_ken_burns() -> None:
    assert smoothstep(-1.0) == 0.0
    assert smoothstep(0.5) == 0.5
    assert smoothstep(2.0) == 1.0
    im = Image.new("RGB", (640, 360), (20, 40, 60))
    out = subpixel_ken_burns(im, 640, 360, zoom=1.1, pan_x=0.4, pan_y=0.6)
    assert out.size == (640, 360)


def test_exposure_and_diversity(tmp_path: Path) -> None:
    white = tmp_path / "white.png"
    dark = tmp_path / "dark.png"
    grad = tmp_path / "grad.png"
    Image.new("RGB", (320, 180), (255, 255, 255)).save(white)
    Image.new("RGB", (320, 180), (0, 0, 0)).save(dark)
    g = Image.new("RGB", (320, 180))
    for x in range(320):
        for y in range(180):
            g.putpixel((x, y), (x % 256, y % 256, 128))
    g.save(grad)

    assert validate_frame_exposure(white)["ok"] is False
    assert validate_frame_exposure(dark)["ok"] is False
    assert validate_frame_exposure(grad)["ok"] is True

    div = check_visual_diversity([white, grad], min_hamming=1)
    assert div["count"] == 2
    assert div["ok"] is True


def test_run_qc_missing_file() -> None:
    res = run_qc("nonexistent_video_file_12345.mp4", profile="youtube_long")
    assert res["verdict"] == "REJECTED"
    assert "youtube_long" in PROFILES


def test_run_qc_synthetic_mp4(tmp_path: Path) -> None:
    ff = find_binary("ffmpeg")
    if subprocess.run([ff, "-version"], capture_output=True).returncode != 0:
        return  # skip if ffmpeg is unavailable in minimal environment

    mp4 = tmp_path / "sample.mp4"
    cmd = [
        ff,
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc=duration=3:size=640x360:rate=30",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=3",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-ar",
        "48000",
        "-shortest",
        str(mp4),
        "-loglevel",
        "error",
    ]
    subprocess.run(cmd, check=True)

    # Confirm graceful execution without requiring whisper/librosa/speechonnxmetrics
    res = run_qc(str(mp4), profile="youtube_short")
    assert res["probe"]["valid"] is True
    assert res["verdict"] in ("APPROVED", "PASS_WITH_NOTES", "PENDING_REVIEW", "REJECTED")
    # Ensure report is fully JSON-serializable
    json.dumps(res)
