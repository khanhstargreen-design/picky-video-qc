"""Core audio, text-normalization, exposure, and perceptual-hash utilities.

Designed with minimal mandatory dependencies (numpy, Pillow). Heavy ML tooling
is never required at import time.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

_VI_DIGITS = ["không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"]

# Example Vietnamese loanword & acronym normalization rules (hyphen-free).
VI_LOANWORD_MAP: List[Tuple[str, str]] = [
    (r"\bFoot-in-the-Door\b", "Bàn chân trong khe cửa"),
    (r"\bMoral Disengagement\b", "Tách rời đạo đức"),
    (r"\bCognitive Dissonance\b", "Bất hòa nhận thức"),
    (r"\bBystander Effect\b", "Hiệu ứng Người ngoài cuộc"),
    (r"\bSunk Cost Fallacy\b", "Ngụy biện chi phí chìm"),
    (r"\bCalifornia\b", "Ca li pho ni a"),
    (r"\bStanford\b", "Sờ tan phót"),
    (r"\bNew York\b", "Niu Oóc"),
    (r"\bTokyo\b", "Tô ki ô"),
    (r"\bVolt\b", "vôn"),
    (r"\b(\d+)V\b", r"\1 vôn"),
    (r"\bA4\b", "a bốn"),
    (r"\bA3\b", "a ba"),
    (r"\b3D\b", "ba đê"),
    (r"\b2D\b", "hai đê"),
    (r"\blivestream\b", "phát trực tiếp"),
    (r"\bsticker\b", "nhãn dán"),
]


def num_to_vi(n: int) -> str:
    """Convert an integer (up to 999,999) into natural spoken Vietnamese."""
    if n < 0:
        return "âm " + num_to_vi(-n)
    if n < 10:
        return _VI_DIGITS[n]
    if n < 20:
        if n == 10:
            return "mười"
        if n == 15:
            return "mười lăm"
        return "mười " + _VI_DIGITS[n % 10]
    if n < 100:
        t, u = divmod(n, 10)
        head = _VI_DIGITS[t] + " mươi"
        if u == 0:
            return head
        if u == 1:
            return head + " mốt"
        if u == 4:
            return head + " tư"
        if u == 5:
            return head + " lăm"
        return head + " " + _VI_DIGITS[u]
    if n < 1000:
        h, rem = divmod(n, 100)
        head = _VI_DIGITS[h] + " trăm"
        if rem == 0:
            return head
        if rem < 10:
            return head + " lẻ " + _VI_DIGITS[rem]
        return head + " " + num_to_vi(rem)
    if n < 1_000_000:
        th, rem = divmod(n, 1000)
        head = num_to_vi(th) + " nghìn"
        if rem == 0:
            return head
        if rem < 100:
            tail = "lẻ " + _VI_DIGITS[rem] if rem < 10 else num_to_vi(rem)
            return head + " không trăm " + tail
        return head + " " + num_to_vi(rem)
    return str(n)


def normalize_vi_tts(
    text: str, extra_map: Optional[List[Tuple[str, str]]] = None
) -> str:
    """Normalize raw Vietnamese script text for TTS without hyphenated hacks."""
    s = text.strip()
    rules = list(extra_map or []) + VI_LOANWORD_MAP
    for pat, rep in rules:
        s = re.sub(pat, rep, s, flags=re.IGNORECASE)
    # Remove thousands separators inside numbers (e.g. 2.466 -> 2466)
    s = re.sub(r"\b(\d{1,3})\.(\d{3})\b", r"\1\2", s)
    # Decimal percentages (e.g. 92.5%)
    s = re.sub(
        r"(\d+)[.,](\d+)\s*%",
        lambda m: (
            f"{num_to_vi(int(m.group(1)))} phẩy "
            f"{num_to_vi(int(m.group(2)))} phần trăm"
        ),
        s,
    )
    s = re.sub(
        r"(\d+)\s*%", lambda m: f"{num_to_vi(int(m.group(1)))} phần trăm", s
    )
    # Split remaining short alphanumeric tokens like B52 or K9
    s = re.sub(
        r"\b([A-Za-z])(\d{1,4})\b",
        lambda m: f"{m.group(1).lower()} {num_to_vi(int(m.group(2)))}",
        s,
    )
    # Remaining integers up to 999,999
    s = re.sub(r"\b(\d{1,6})\b", lambda m: num_to_vi(int(m.group(1))), s)
    # Strip remaining hyphens between letters so TTS engines stay smooth
    s = re.sub(r"(?<=[A-Za-zÀ-ỹ])-(?=[A-Za-zÀ-ỹ])", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def assert_clean_tts_text(tts_text: str) -> List[str]:
    """Flag raw digits, alphanumeric tokens, or hyphenated phonetic hacks."""
    defects: List[str] = []
    alnum = re.findall(r"\b[A-Za-zÀ-ỹ]*\d+[A-Za-zÀ-ỹ]*\b", tts_text)
    if alnum:
        defects.append(f"RAW_DIGITS_OR_ALNUM: {alnum}")
    hyph = re.findall(r"\b[A-Za-zÀ-ỹ]+-[A-Za-zÀ-ỹ]+(?:-[A-Za-zÀ-ỹ]+)*\b", tts_text)
    if hyph:
        defects.append(f"HYPHENATED_PHONETIC: {hyph}")
    return defects


def find_binary(name: str) -> str:
    """Resolve an executable from PATH, falling back to the bare command name."""
    found = shutil.which(name)
    return found if found else name


def master_studio_voice(
    raw_voice_wav: Path,
    out_wav: Path,
    lang: str = "en",
    target_lufs: float = -14.5,
    true_peak_db: float = -2.0,
) -> None:
    """Linear broadcast vocal mastering with gentle EQ, compression, and peak safety."""
    ff = find_binary("ffmpeg")
    if lang == "vi":
        eq = (
            "highpass=f=105,lowpass=f=16000,"
            "equalizer=f=175:t=q:w=1.1:g=-4.5,"
            "equalizer=f=3000:t=q:w=1.3:g=1.5"
        )
    else:
        eq = (
            "highpass=f=90,lowpass=f=16000,"
            "equalizer=f=180:t=q:w=1.2:g=-4.5,"
            "equalizer=f=3200:t=q:w=1.4:g=2.0"
        )
    comp = "acompressor=threshold=-20dB:ratio=2.0:attack=15:release=140:makeup=1.0"
    pre_af = f"{eq},{comp}"
    probe = subprocess.run(
        [
            ff,
            "-y",
            "-i",
            str(raw_voice_wav),
            "-af",
            f"{pre_af},loudnorm=I={target_lufs}:TP={true_peak_db}:LRA=11:print_format=json",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    m = re.search(r"\{[\s\S]*?\"input_i\"[\s\S]*?\}", probe.stderr)
    gain_db = 0.0
    if m:
        stats = json.loads(m.group(0))
        in_i = float(stats.get("input_i", target_lufs))
        in_tp = float(stats.get("input_tp", -3.0))
        desired = target_lufs - in_i
        max_safe = -0.6 - in_tp
        gain_db = max(-12.0, min(desired, max_safe, 12.0))
    final_af = f"{pre_af},volume={gain_db:.2f}dB"
    subprocess.run(
        [
            ff,
            "-y",
            "-v",
            "error",
            "-i",
            str(raw_voice_wav),
            "-af",
            final_af,
            "-ar",
            "48000",
            "-ac",
            "2",
            str(out_wav),
        ],
        check=True,
    )


def validate_frame_exposure(
    image_path: Path,
    max_white_ratio: float = 0.22,
    max_center_black_ratio: float = 0.65,
) -> Dict[str, object]:
    """Detect blown-out whiteout or blocked dark-center frames before full render."""
    im = Image.open(image_path).convert("L")
    arr = np.asarray(im, dtype=np.uint8)
    h, w = arr.shape
    white_ratio = float(np.mean(arr > 240))
    cy0, cy1 = int(h * 0.20), int(h * 0.80)
    cx0, cx1 = int(w * 0.20), int(w * 0.80)
    center_black = float(np.mean(arr[cy0:cy1, cx0:cx1] < 18))

    issues: List[str] = []
    if white_ratio > max_white_ratio:
        issues.append(
            f"OVEREXPOSED_WHITEOUT ({white_ratio * 100:.1f}% > {max_white_ratio * 100:.0f}%)"
        )
    if center_black > max_center_black_ratio:
        issues.append(
            f"BLOCKED_DARK_CENTER ({center_black * 100:.1f}% > {max_center_black_ratio * 100:.0f}%)"
        )
    return {
        "ok": len(issues) == 0,
        "white_ratio": round(white_ratio, 4),
        "center_black_ratio": round(center_black, 4),
        "issues": issues,
    }


def dhash64(image_path: Path) -> int:
    """Compute a 64-bit difference hash (dHash) for visual diversity checks."""
    im = Image.open(image_path).convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(im, dtype=np.int16)
    bits = (arr[:, 1:] > arr[:, :-1]).flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def check_visual_diversity(
    image_paths: List[Path], min_hamming: int = 12
) -> Dict[str, object]:
    """Verify scenes are visually distinct to catch static/templated repetition."""
    if len(image_paths) < 2:
        return {"ok": True, "min_hamming": 64, "count": len(image_paths)}
    hashes = [dhash64(p) for p in image_paths]
    min_dist = 64
    for i in range(len(hashes)):
        for j in range(i + 1, len(hashes)):
            d = (hashes[i] ^ hashes[j]).bit_count()
            if d < min_dist:
                min_dist = d
    return {
        "ok": min_dist >= min_hamming,
        "min_hamming": min_dist,
        "count": len(image_paths),
    }


def smoothstep(u: float) -> float:
    """C1-smooth ease-in-out curve clamped to [0, 1]."""
    u = max(0.0, min(1.0, float(u)))
    return u * u * (3.0 - 2.0 * u)


def subpixel_ken_burns(
    im: Image.Image,
    out_w: int,
    out_h: int,
    zoom: float,
    pan_x: float = 0.5,
    pan_y: float = 0.5,
    resampling: Optional[int] = None,
) -> Image.Image:
    """Floating-point subpixel Ken Burns crop+resize to avoid integer-snap jitter."""
    if resampling is None:
        resampling = Image.Resampling.BICUBIC
    src_w, src_h = float(im.width), float(im.height)
    target_ar = float(out_w) / float(out_h)
    src_ar = src_w / src_h

    if src_ar >= target_ar:
        base_h = src_h
        base_w = base_h * target_ar
    else:
        base_w = src_w
        base_h = base_w / target_ar

    z = max(1.0, float(zoom))
    cw = base_w / z
    ch = base_h / z
    px = max(0.0, min(1.0, float(pan_x)))
    py = max(0.0, min(1.0, float(pan_y)))

    x0 = (src_w - cw) * px
    y0 = (src_h - ch) * py
    return im.resize((int(out_w), int(out_h)), resampling, box=(x0, y0, x0 + cw, y0 + ch))
