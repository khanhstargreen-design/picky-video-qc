#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""picky-qc: Anti-AI-Slop Forensic Video Quality Control CLI.

Runs 6 independent forensic QC layers against a rendered video:
  1. Audio forensics: EBU R128 loudness (LUFS / LRA / True Peak), Crest Factor,
     2nd-order digital clicks/pops, 80-300 Hz muddy bass ratio, volume jumps,
     dead silence, plus optional perceptual MOS (NISQA + DNSMOS).
  2. Speaker pitch drift (optional, via librosa): detects unexpected F0_med
     jumps above a configurable ceiling (e.g. 155 Hz).
  3. Multi-window STT sync (optional, via faster-whisper): samples windows
     across the full video duration and compares to script/timeline text.
  4. Visual diversity (dHash/pHash): flags static or templated renders.
  5. Exposure, occlusion & subtitle margin (Gates 3B/3C/3D): detects blown-out
     whiteout frames, blocked-camera dark centers, foreground occluders (3D
     renders when scipy is installed), and subtitle edge clipping.
  6. Asset provenance (Gate 6): verifies `asset_manifest.json` licensing and
     CC-BY attribution credits against upload metadata.

All heavy ML dependencies (`faster-whisper`, `speechonnxmetrics`, `librosa`,
`scipy`) are strictly optional and gracefully skipped with explicit reasons
when absent.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
from PIL import Image

from .core import dhash64, find_binary

AI_NAME_PAT = re.compile(
    r"(generated|algorithmic|midjourney|stable.?diffusion|dall.?e|firefly|"
    r"ai[_ -]?art|synthid|imagen)",
    re.IGNORECASE,
)
ATTRIBUTION_LICENSES = ("cc-by", "cc by", "cc-by-sa", "cc by-sa")

PROFILES: Dict[str, Dict[str, Any]] = {
    "youtube_long": {
        "target_lufs": -14.5,
        "max_f0_hz": None,
        "zero_ai_images": False,
        "require_human_listen": False,
    },
    "youtube_short": {
        "target_lufs": -14.0,
        "max_f0_hz": None,
        "zero_ai_images": False,
        "require_human_listen": False,
    },
    "documentary": {
        "target_lufs": -14.5,
        "max_f0_hz": 155.0,
        "zero_ai_images": True,
        "require_human_listen": False,
    },
    "custom": {
        "target_lufs": -14.5,
        "max_f0_hz": None,
        "zero_ai_images": False,
        "require_human_listen": False,
    },
}


def _run(cmd: List[str], timeout: int = 180) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def _ffprobe_info(video_path: str) -> Dict[str, Any]:
    proc = _run(
        [
            find_binary("ffprobe"),
            "-v",
            "error",
            "-show_entries",
            "format=duration,size:stream=codec_type,codec_name,width,height,r_frame_rate,sample_rate,channels",
            "-of",
            "json",
            video_path,
        ]
    )
    if proc.returncode != 0:
        return {"valid": False, "error": proc.stderr.strip()}
    data = json.loads(proc.stdout)
    streams = data.get("streams", [])
    fmt = data.get("format", {})
    vs = next((s for s in streams if s.get("codec_type") == "video"), {})
    aus = next((s for s in streams if s.get("codec_type") == "audio"), {})
    return {
        "valid": bool(vs),
        "duration_sec": round(float(fmt.get("duration") or 0.0), 3),
        "size_mb": round(int(fmt.get("size") or 0) / (1024 * 1024), 2),
        "width": int(vs.get("width") or 0),
        "height": int(vs.get("height") or 0),
        "video_codec": vs.get("codec_name", ""),
        "audio_codec": aus.get("codec_name", ""),
        "sample_rate": int(aus.get("sample_rate") or 0),
        "channels": int(aus.get("channels") or 0),
    }


def _ebur128(video_path: str) -> Dict[str, float]:
    proc = _run(
        [find_binary("ffmpeg"), "-i", video_path, "-af", "ebur128=peak=true", "-f", "null", "-"]
    )
    m_i = re.findall(r"I:\s*(-?[0-9.]+)\s*LUFS", proc.stderr)
    m_lra = re.findall(r"LRA:\s*([0-9.]+)\s*LU", proc.stderr)
    m_tpk = re.findall(r"Peak:\s*(-?[0-9.]+)\s*dBFS", proc.stderr)
    return {
        "integrated_lufs": float(m_i[-1]) if m_i else -70.0,
        "lra_lu": float(m_lra[-1]) if m_lra else 0.0,
        "true_peak_dbfs": float(m_tpk[-1]) if m_tpk else -99.0,
    }


def _broadcast_hygiene(video_path: str) -> Dict[str, Any]:
    ff = find_binary("ffmpeg")
    blk = _run(
        [ff, "-v", "info", "-i", video_path, "-vf", "blackdetect=d=0.5:pix_th=0.10", "-an", "-f", "null", "-"]
    )
    frz = _run(
        [ff, "-v", "info", "-i", video_path, "-vf", "freezedetect=n=0.002:d=8.0", "-an", "-f", "null", "-"]
    )
    blacks = [
        round(float(m.group(3)), 2)
        for m in re.finditer(
            r"black_start:([0-9.]+)\s+black_end:([0-9.]+)\s+black_duration:([0-9.]+)",
            blk.stderr,
        )
    ]
    freezes = [
        round(float(m.group(3)), 2)
        for m in re.finditer(r"freeze_duration:\s*([0-9.]+)", frz.stderr)
    ]
    return {"black_intervals": blacks, "freeze_gt_8s": freezes}


def _waveform_forensics(video_path: str, tmp_dir: Path) -> Dict[str, Any]:
    """Decode f32le 48kHz mono audio and compute waveform health metrics."""
    ff = find_binary("ffmpeg")
    wav_path = tmp_dir / "audio_48k_f32.wav"
    _run(
        [
            ff,
            "-y",
            "-i",
            video_path,
            "-vn",
            "-ac",
            "1",
            "-ar",
            "48000",
            "-c:a",
            "pcm_f32le",
            str(wav_path),
            "-loglevel",
            "error",
        ]
    )
    if not wav_path.exists():
        return {
            "wav_48k": "",
            "has_audio": False,
            "rms_db": -99.0,
            "sample_peak_db": -99.0,
            "crest_factor_db": 0.0,
            "clip_ratio": 0.0,
            "clicks_60s": 0,
            "clicks_total": 0,
            "bass_80_300hz_ratio": 0.0,
            "volume_jumps_gt_10db": [],
            "dead_silences_gt_2s": [],
        }

    data, sr = sf.read(wav_path, dtype="float32")
    if data.ndim > 1:
        data = np.mean(data, axis=1)

    rms = float(np.sqrt(np.mean(data**2))) if len(data) else 0.0
    rms_db = 20.0 * np.log10(max(1e-8, rms))
    peak_db = 20.0 * np.log10(max(1e-8, float(np.max(np.abs(data))))) if len(data) else -99.0
    crest_db = round(peak_db - rms_db, 2)

    clip_ratio = float(np.sum(np.abs(data) >= 0.992) / max(1, len(data)))
    d2 = (
        np.abs(data[2:] - 2.0 * data[1:-1] + data[:-2])
        if len(data) > 2
        else np.array([], dtype=np.float32)
    )
    click_mask = d2 > 0.50
    clicks_60s = int(np.sum(click_mask[: min(len(d2), sr * 60)]))
    clicks_total = int(np.sum(click_mask))

    win_db = [
        20.0 * np.log10(max(1e-7, float(np.sqrt(np.mean(data[i : i + sr] ** 2)))))
        for i in range(0, len(data) - sr + 1, sr)
    ]
    jumps = [
        {"sec": i, "delta_db": round(abs(win_db[i] - win_db[i - 1]), 2)}
        for i in range(1, len(win_db))
        if win_db[i] > -38.0
        and win_db[i - 1] > -38.0
        and abs(win_db[i] - win_db[i - 1]) > 10.0
    ]

    sil = _run(
        [ff, "-i", str(wav_path), "-af", "silencedetect=noise=-45dB:d=2.0", "-f", "null", "-"]
    )
    dead_silences = [
        round(float(m.group(1)), 2)
        for m in re.finditer(r"silence_duration:\s*([0-9.]+)", sil.stderr)
    ]

    seg_m = data[: min(len(data), sr * 60)]
    if len(seg_m) >= 4096:
        freqs = np.fft.rfftfreq(len(seg_m), d=1.0 / sr)
        mag2 = np.abs(np.fft.rfft(seg_m)) ** 2
        total_e = float(np.sum(mag2[(freqs >= 80) & (freqs <= 8000)]))
        bass_e = float(np.sum(mag2[(freqs >= 80) & (freqs <= 300)]))
        bass_mud_ratio = round(bass_e / max(1e-9, total_e), 3)
    else:
        bass_mud_ratio = 0.0

    return {
        "wav_48k": str(wav_path),
        "has_audio": True,
        "rms_db": round(rms_db, 2),
        "sample_peak_db": round(peak_db, 2),
        "crest_factor_db": crest_db,
        "clip_ratio": round(clip_ratio, 6),
        "clicks_60s": clicks_60s,
        "clicks_total": clicks_total,
        "bass_80_300hz_ratio": bass_mud_ratio,
        "volume_jumps_gt_10db": jumps,
        "dead_silences_gt_2s": dead_silences,
    }


def _load_timeline(video_dir: Path) -> List[Dict[str, Any]]:
    for cand in (
        video_dir / "voice_timeline.json",
        video_dir / "work" / "voice_timeline.json",
        video_dir / "voice_timeline_full.json",
        video_dir / "work_audio" / "voice_timeline.json",
    ):
        if cand.exists():
            try:
                tl = json.loads(cand.read_text(encoding="utf-8", errors="replace"))
            except Exception:
                continue
            items = tl if isinstance(tl, list) else (tl.get("segments") or tl.get("items") or [])
            out: List[Dict[str, Any]] = []
            for it in items:
                txt = str(it.get("text_display") or it.get("text") or it.get("spoken") or "")
                s = float(it.get("start_sec", it.get("start", 0.0)) or 0.0)
                e = float(it.get("end_sec", it.get("end", s)) or s)
                if txt:
                    out.append({"s": s, "e": e, "t": txt})
            return out
    return []


def _pitch_consistency_gate(
    wav_48k: str,
    work_dir: Path,
    duration_sec: float,
    max_f0_hz: Optional[float],
) -> Dict[str, Any]:
    """Optional Gate 2B: Detect speaker pitch drift above max_f0_hz using librosa."""
    if max_f0_hz is None:
        return {"checked": False, "reason": "max_f0_hz not configured for profile", "drift_hits": []}
    if not wav_48k or not Path(wav_48k).exists():
        return {"checked": False, "reason": "no audio track", "drift_hits": []}
    try:
        import librosa  # type: ignore[import-not-found]
    except ImportError:
        return {
            "checked": False,
            "reason": "librosa not installed (install picky-video-qc[audio])",
            "drift_hits": [],
        }

    data, sr48 = sf.read(wav_48k, dtype="float32")
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    y = data[::3]
    sr = max(1, sr48 // 3)

    timeline = _load_timeline(work_dir)
    if timeline:
        segments = [{"start": it["s"], "end": it["e"], "text": it["t"]} for it in timeline]
        mode = "voice_timeline"
    else:
        segments = [
            {"start": float(t), "end": min(float(duration_sec), float(t + 4)), "text": ""}
            for t in range(0, max(0, int(duration_sec) - 1), 4)
        ]
        mode = "window_4s"

    drift_hits: List[Dict[str, Any]] = []
    meds: List[float] = []
    for seg in segments:
        start = float(seg.get("start", 0.0))
        end = float(seg.get("end", 0.0))
        if (end - start) < 1.5:
            continue
        sy = y[int(start * sr) : int(end * sr)]
        if len(sy) < int(1.5 * sr):
            continue
        rms = librosa.feature.rms(y=sy, frame_length=1024, hop_length=256)[0]
        f0 = librosa.yin(sy, fmin=65.0, fmax=350.0, sr=sr, frame_length=1024, hop_length=256)
        n = min(len(rms), len(f0))
        if n == 0:
            continue
        rms, f0 = rms[:n], f0[:n]
        mask = (
            (rms > max(0.008, 0.25 * float(np.percentile(rms, 90))))
            & (f0 > 68.0)
            & (f0 < 320.0)
        )
        if int(np.sum(mask)) < 10:
            continue
        f0_med = round(float(np.median(f0[mask])), 1)
        meds.append(f0_med)
        if f0_med > max_f0_hz:
            drift_hits.append(
                {
                    "start_sec": round(start, 2),
                    "end_sec": round(end, 2),
                    "ts_mmss": f"{int(start) // 60}:{int(start) % 60:02d}",
                    "f0_med_hz": f0_med,
                    "text": str(seg.get("text", ""))[:100],
                }
            )

    return {
        "checked": True,
        "mode": mode,
        "segments_checked": len(meds),
        "median_f0_hz": round(float(np.median(meds)), 1) if meds else None,
        "threshold_hz": max_f0_hz,
        "drift_hits": drift_hits,
    }


def _perceptual_mos(wav_path: str, duration_sec: float, tmp_dir: Path) -> Dict[str, Any]:
    """Optional Gate 1: NISQA + DNSMOS perceptual speech MOS via speechonnxmetrics."""
    if not wav_path or not Path(wav_path).exists():
        return {"checked": False, "reason": "no audio track", "slices": {}, "average": {}}
    try:
        import speechonnxmetrics as som  # type: ignore[import-not-found]
    except ImportError:
        return {
            "checked": False,
            "reason": "speechonnxmetrics not installed (install picky-video-qc[audio])",
            "slices": {},
            "average": {},
        }

    data, sr = sf.read(wav_path, dtype="float32")
    if duration_sec <= 28.0:
        slices: List[Tuple[str, float, float]] = [("full", 0.0, duration_sec)]
    else:
        mid = max(0.0, duration_sec * 0.5 - 7.5)
        end = max(0.0, duration_sec - 16.0)
        slices = [("start", 0.0, 15.0), ("mid", mid, mid + 15.0), ("end", end, end + 15.0)]

    per_slice: Dict[str, Dict[str, float]] = {}
    for label, s0, s1 in slices:
        seg = data[int(s0 * sr) : int(s1 * sr)]
        if len(seg) < sr // 2:
            continue
        seg_path = tmp_dir / f"mos_{label}.wav"
        sf.write(seg_path, seg, sr)
        res = som.score(str(seg_path), ["nisqa", "dnsmos"])
        per_slice[label] = {k: round(float(v), 3) for k, v in res.items()}

    keys = list(next(iter(per_slice.values())).keys()) if per_slice else []
    avg = {k: round(float(np.mean([per_slice[s][k] for s in per_slice])), 3) for k in keys}
    return {"checked": bool(per_slice), "slices": per_slice, "average": avg}


def _extract_expected_text(script_path: Optional[Path]) -> str:
    if not script_path or not script_path.exists():
        return ""
    try:
        data = json.loads(script_path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return ""
    parts: List[str] = []
    for item in data.get("chapters", []) or data.get("scenes", []) or data.get("acts", []) or []:
        for k in ("text", "narration"):
            if isinstance(item.get(k), str):
                parts.append(item[k])
        for seg in item.get("segments", []) or []:
            if isinstance(seg.get("text"), str):
                parts.append(seg["text"])
            elif isinstance(seg.get("text_display"), str):
                parts.append(seg["text_display"])
        for para in item.get("paragraphs", []) or []:
            if isinstance(para, str):
                parts.append(para)
        for cl in item.get("clauses", []) or []:
            if isinstance(cl, (list, tuple)) and cl and isinstance(cl[0], str):
                parts.append(cl[0])
    return " ".join(parts).strip()


def _stt_multiwindow_gate(
    wav_path: str,
    video_dir: Path,
    script_path: Optional[str],
    duration_sec: float,
    tmp_dir: Path,
    lang: str = "en",
    whisper_model: str = "small",
) -> Dict[str, Any]:
    """Optional Gate 1B: Multi-window STT sync check via faster-whisper."""
    if not wav_path or not Path(wav_path).exists():
        return {"checked": False, "reason": "no audio track"}
    try:
        from faster_whisper import WhisperModel  # type: ignore[import-not-found]
    except ImportError:
        return {
            "checked": False,
            "reason": "faster-whisper not installed (install picky-video-qc[stt])",
        }

    timeline = _load_timeline(video_dir)
    if timeline and max(float(it.get("e", 0.0)) for it in timeline) > duration_sec * 1.3:
        timeline = []
    sp = Path(script_path) if script_path else None
    if not sp:
        for cand in ("short_spec.json", "episode_script.json", "script.json"):
            if (video_dir / cand).exists():
                sp = video_dir / cand
                break
    full_expected = _extract_expected_text(sp)

    win = 45.0
    n_cov = 1 if duration_sec <= win else max(3, min(10, int(duration_sec // 90)))
    starts = sorted(
        set(
            round(
                max(
                    0.0,
                    min(
                        max(0.0, duration_sec - win),
                        max(0.0, duration_sec - win) * i / max(1, n_cov - 1),
                    ),
                ),
                1,
            )
            for i in range(n_cov)
        )
    )

    ff = find_binary("ffmpeg")
    clips: List[Tuple[float, Path]] = []
    for i, s0 in enumerate(starts):
        cp = tmp_dir / f"sttw_{i:02d}.wav"
        _run(
            [
                ff,
                "-y",
                "-ss",
                f"{s0:.2f}",
                "-t",
                f"{win:.1f}",
                "-i",
                wav_path,
                "-ar",
                "16000",
                "-ac",
                "1",
                str(cp),
                "-loglevel",
                "error",
            ]
        )
        if cp.exists():
            clips.append((s0, cp))

    if not clips:
        return {"checked": False, "reason": "could not slice audio windows"}

    try:
        model = WhisperModel(whisper_model, device="cpu", compute_type="int8")
    except Exception as exc:
        return {"checked": False, "reason": f"WhisperModel load failed: {exc}"}

    windows: List[Dict[str, Any]] = []
    for s0, cp in clips:
        segs, _ = model.transcribe(str(cp), language=lang, beam_size=2)
        seg_list = list(segs)
        tr = " ".join(x.text.strip() for x in seg_list).strip()
        speech_dur = sum(max(0.0, x.end - x.start) for x in seg_list)

        if timeline:
            exp = " ".join(it["t"] for it in timeline if it["e"] > s0 and it["s"] < s0 + win)
        elif full_expected:
            n = len(full_expected)
            a = int(n * s0 / max(1.0, duration_sec))
            exp = full_expected[max(0, a - 100) : a + int(n * win / max(1.0, duration_sec)) + 100]
        else:
            exp = ""

        e_l, t_l = exp.lower(), tr.lower()
        tw = set(re.findall(r"\w+", t_l))
        ew = set(re.findall(r"\w+", e_l))
        overlap = len(tw & ew) / max(1, len(tw)) if tw else 0.0
        seq = SequenceMatcher(None, e_l, t_l).ratio() if (e_l and t_l) else 0.0
        sim = round(max(overlap, seq), 3) if exp else None
        wps = round(len(tr.split()) / max(1.0, speech_dur), 2) if (tr and speech_dur > 1.0) else None
        windows.append(
            {
                "start_sec": s0,
                "similarity": sim,
                "stt_words_per_sec": wps,
                "heard": tr[:160],
                "expected": exp[:160],
            }
        )

    scored = [w for w in windows if w["similarity"] is not None]
    worst = min(scored, key=lambda w: w["similarity"]) if scored else None
    script_wps = (
        round(len(full_expected.split()) / max(1.0, duration_sec), 2) if full_expected else None
    )
    return {
        "checked": True,
        "windows_checked": len(windows),
        "timeline_aligned": bool(timeline),
        "min_similarity": worst["similarity"] if worst else None,
        "script_words_per_sec": script_wps,
        "worst_window": worst,
        "windows": windows,
    }


def _check_frame_exposure(img_path: Path) -> Dict[str, Any]:
    img = Image.open(img_path).convert("L").resize((480, 270), Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.uint8)
    white_pct = float(np.mean(arr > 240))
    h, w = arr.shape
    center = arr[int(h * 0.20) : int(h * 0.80), int(w * 0.20) : int(w * 0.80)]
    center_dark_pct = float(np.mean(center < 18))
    arr_i16 = arr.astype(np.int16)
    card = arr_i16[int(h * 0.08) : int(h * 0.80), :]
    card_bright_pct = float(np.mean(card > 120))
    sharp_dx = float(np.mean(np.abs(np.diff(card, axis=1)) > 50))
    sharp_dy = float(np.mean(np.abs(np.diff(card, axis=0)) > 50))
    is_dark_2d_card = (card_bright_pct > 0.003) and (sharp_dx > 0.004 or sharp_dy > 0.004)
    return {
        "white_pct": round(white_pct, 4),
        "center_dark_pct": round(center_dark_pct, 4),
        "is_dark_2d_card": is_dark_2d_card,
    }


def _visual_exposure_gate(
    video_path: str, video_dir: Path, duration_sec: float, tmp_dir: Path
) -> Dict[str, Any]:
    """Gate 3B: Detect whiteout (>22% luma>240) and blocked dark-center frames."""
    ff = find_binary("ffmpeg")
    whiteout_hits: List[Dict[str, Any]] = []
    blocked_hits: List[Dict[str, Any]] = []

    n_samples = max(4, min(48, int(max(4, duration_sec // 12))))
    for idx in range(n_samples):
        ts = min(max(0.1, duration_sec - 0.1), (idx + 0.5) * (duration_sec / n_samples))
        jpg = tmp_dir / f"exp_{idx:02d}.jpg"
        _run(
            [ff, "-y", "-ss", f"{ts:.2f}", "-i", video_path, "-frames:v", "1", "-q:v", "3", str(jpg), "-loglevel", "error"]
        )
        if jpg.exists():
            st = _check_frame_exposure(jpg)
            if st["white_pct"] > 0.22:
                whiteout_hits.append({"source": f"mp4@{ts:.1f}s", **st})
            if st["center_dark_pct"] > 0.96 and not st["is_dark_2d_card"]:
                blocked_hits.append({"source": f"mp4@{ts:.1f}s", **st})

    clips_dir = video_dir / "blender_clips"
    clips_checked = 0
    if clips_dir.exists():
        clip_files = sorted(
            list(clips_dir.rglob("*.mp4"))
            + list(clips_dir.rglob("*.png"))
            + list(clips_dir.rglob("*.jpg"))
        )
        for c_idx, cf in enumerate(clip_files):
            clips_checked += 1
            target_img: Optional[Path]
            if cf.suffix.lower() == ".mp4":
                jpg = tmp_dir / f"bclip_{c_idx:03d}.jpg"
                _run([ff, "-y", "-ss", "1.0", "-i", str(cf), "-frames:v", "1", "-q:v", "3", str(jpg), "-loglevel", "error"])
                target_img = jpg if jpg.exists() else None
            else:
                target_img = cf
            if target_img and target_img.exists():
                st = _check_frame_exposure(target_img)
                rel = str(cf.relative_to(clips_dir))
                if st["white_pct"] > 0.22:
                    whiteout_hits.append({"source": f"blender_clips/{rel}", **st})
                if st["center_dark_pct"] > 0.68:
                    blocked_hits.append({"source": f"blender_clips/{rel}", **st})

    return {
        "mp4_samples_checked": n_samples,
        "blender_clips_checked": clips_checked,
        "whiteout_hits": whiteout_hits[:20],
        "blocked_camera_hits": blocked_hits[:20],
    }


def _occluder_stats(img_path: Path) -> Dict[str, Any]:
    from scipy import ndimage  # type: ignore[import-not-found]

    g = np.asarray(
        Image.open(img_path).convert("L").resize((320, 180), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    h0 = g.shape[0]
    g = g[int(h0 * 0.08) : int(h0 * 0.80)]
    h, w = g.shape
    border = np.concatenate(
        [g[:, : int(w * 0.08)].ravel(), g[:, -int(w * 0.08) :].ravel(), g[: int(h * 0.1)].ravel()]
    )
    fg = np.abs(g - float(np.median(border))) > 45
    lab, n = ndimage.label(fg)
    if n == 0:
        return {"blob_area": 0.0, "blob_height_span": 0.0, "touches_bottom": False}
    sizes = ndimage.sum(fg, lab, range(1, n + 1))
    blob = lab == (int(np.argmax(sizes)) + 1)
    ys, _ = np.where(blob)
    dx = np.abs(np.diff(g, axis=1, prepend=g[:, :1]))
    dy = np.abs(np.diff(g, axis=0, prepend=g[:1, :]))
    edge_in_blob = float(np.mean((dx[blob] > 12) | (dy[blob] > 12)))
    std_in_blob = float(np.std(g[blob]))
    return {
        "blob_area": round(float(blob.mean()), 3),
        "blob_height_span": round(float((ys.max() - ys.min() + 1) / h), 2),
        "touches_bottom": bool(ys.max() >= h - 2),
        "edge_in_blob": round(edge_in_blob, 3),
        "std_in_blob": round(std_in_blob, 1),
    }


def _occlusion_gate(
    video_path: str,
    video_dir: Path,
    duration_sec: float,
    tmp_dir: Path,
    force_check: bool = False,
) -> Dict[str, Any]:
    """Gate 3C: Detect large foreground occluders blocking the camera (3D renders)."""
    clips_dir = video_dir / "blender_clips"
    if not clips_dir.exists() and not force_check:
        return {"frames_checked": 0, "occluder_hits": [], "mode": "skipped_non_3d"}
    try:
        import scipy  # noqa: F401  # type: ignore[import-not-found]
    except ImportError:
        return {
            "frames_checked": 0,
            "occluder_hits": [],
            "mode": "skipped_scipy_missing",
        }

    ff = find_binary("ffmpeg")
    hits: List[Dict[str, Any]] = []
    sources: List[Tuple[str, Path]] = []
    n = max(4, min(60, int(max(4, duration_sec // 8))))
    for i in range(n):
        ts = min(max(0.1, duration_sec - 0.1), (i + 0.5) * duration_sec / n)
        jp = tmp_dir / f"occ_{i:02d}.jpg"
        _run([ff, "-y", "-ss", f"{ts:.2f}", "-i", video_path, "-frames:v", "1", "-q:v", "3", str(jp), "-loglevel", "error"])
        if jp.exists():
            sources.append((f"mp4@{ts:.1f}s", jp))
    if clips_dir.exists():
        for d in sorted(p for p in clips_dir.iterdir() if p.is_dir()):
            frames = sorted(d.glob("*.png")) + sorted(d.glob("*.jpg"))
            sample = (frames[:1] + frames[len(frames) // 2 : len(frames) // 2 + 1] + frames[-1:]) if frames else []
            for fr in sample:
                sources.append((f"blender_clips/{d.name}/{fr.name}", fr))

    for label, p in sources:
        st = _occluder_stats(p)
        if (
            st["blob_area"] > 0.34
            and st["blob_height_span"] >= 0.80
            and st["touches_bottom"]
            and st.get("edge_in_blob", 0.0) < 0.14
            and st.get("std_in_blob", 0.0) < 36.0
        ):
            hits.append({"source": label, **st})
    return {"frames_checked": len(sources), "occluder_hits": hits[:20], "mode": "checked"}


def _subtitle_safe_margin_gate(
    video_path: str, video_dir: Path, probe: Dict[str, Any], tmp_dir: Path
) -> Dict[str, Any]:
    """Gate 3D: Check .ass/.srt safe margins and burned-in subtitle edge clipping."""
    w = int(probe.get("width") or 1920)
    h = int(probe.get("height") or 1080)
    dur = float(probe.get("duration_sec") or 0.0)
    ass_issues: List[str] = []
    srt_issues: List[str] = []
    pixel_clips: List[Dict[str, Any]] = []

    sub_files: List[Path] = []
    for pat in ("*.ass", "*.srt"):
        sub_files.extend(video_dir.glob(pat))
        for sub in ("subtitles", "subs"):
            sd = video_dir / sub
            if sd.exists():
                sub_files.extend(sd.glob(pat))

    for sf_path in sorted(set(sub_files)):
        txt = sf_path.read_text(encoding="utf-8", errors="replace")
        if sf_path.suffix.lower() == ".ass":
            m_rx = re.search(r"PlayResX:\s*(\d+)", txt)
            rx = int(m_rx.group(1)) if m_rx else w
            m_wrap = re.search(r"WrapStyle:\s*(\d+)", txt)
            wrap_style = int(m_wrap.group(1)) if m_wrap else 0
            styles: Dict[str, Dict[str, int]] = {}
            fmt_cols: List[str] = []
            for line in txt.splitlines():
                ls = line.strip()
                if ls.startswith("Format:") and "MarginL" in ls:
                    fmt_cols = [c.strip() for c in ls.split(":", 1)[1].split(",")]
                elif ls.startswith("Style:") and fmt_cols:
                    vals = [v.strip() for v in ls.split(":", 1)[1].split(",")]
                    row = dict(zip(fmt_cols, vals))
                    name = row.get("Name", "Default")
                    fs = int(float(row.get("Fontsize", 48) or 48))
                    ml = int(float(row.get("MarginL", 10) or 10))
                    mr = int(float(row.get("MarginR", 10) or 10))
                    styles[name] = {"fontsize": fs, "margin_l": ml, "margin_r": mr}
                    if ml / max(1, rx) < 0.04 or mr / max(1, rx) < 0.04:
                        ass_issues.append(
                            f"{sf_path.name} style '{name}': MarginL={ml}/MarginR={mr} < 4% of PlayResX={rx}"
                        )
                elif ls.startswith("Dialogue:"):
                    parts = ls.split(",", 9)
                    if len(parts) >= 10:
                        st_name = parts[3].strip()
                        st = styles.get(st_name, {"fontsize": 48, "margin_l": 20, "margin_r": 20})
                        clean = re.sub(r"\{[^}]*\}", "", parts[9]).replace("\\N", "\n").replace("\\n", "\n")
                        avail = max(100, rx - st["margin_l"] - st["margin_r"])
                        for seg in clean.splitlines():
                            est_w = len(seg.strip()) * st["fontsize"] * 0.52
                            if est_w > avail * (1.0 if wrap_style == 2 else 1.35):
                                ass_issues.append(
                                    f"{sf_path.name}: line '{seg[:36]}...' est {int(est_w)}px > safe {avail}px"
                                )
                                break
        elif sf_path.suffix.lower() == ".srt":
            max_chars = 34 if h > w else 64
            for line in txt.splitlines():
                ls = line.strip()
                if not ls or ls.isdigit() or "-->" in ls:
                    continue
                clean = re.sub(r"<[^>]+>", "", ls)
                if len(clean) > max_chars:
                    srt_issues.append(
                        f"{sf_path.name}: line len {len(clean)} > {max_chars} ('{clean[:36]}...')"
                    )
                    if len(srt_issues) >= 5:
                        break

    ff = find_binary("ffmpeg")
    ts_list = [0.5, 2.5] if dur > 3.0 else [max(0.1, dur * 0.2)]
    for i in range(6):
        ts_list.append(round(min(max(0.1, dur - 0.1), (i + 0.5) * dur / 6.0), 2))
    edge_px = max(4, int(w * 0.005))
    for i, ts in enumerate(sorted(set(ts_list))):
        jp = tmp_dir / f"sub_edge_{i:02d}.jpg"
        _run([ff, "-y", "-ss", f"{ts:.2f}", "-i", video_path, "-frames:v", "1", "-q:v", "3", str(jp), "-loglevel", "error"])
        if not jp.exists():
            continue
        arr = np.asarray(Image.open(jp).convert("RGB"), dtype=np.int16)
        ih, iw = arr.shape[:2]
        y0, y1 = int(ih * 0.78), int(ih * 0.96)
        band = arr[y0:y1]
        luma = 0.299 * band[:, :, 0] + 0.587 * band[:, :, 1] + 0.114 * band[:, :, 2]
        sat = np.max(band, axis=2) - np.min(band, axis=2)
        text_mask = (luma > 210) & (sat < 55)
        text_rows = np.sum(text_mask[:, int(iw * 0.25) : int(iw * 0.75)], axis=1) >= 15
        above = arr[int(ih * 0.72) : y0]
        above_l = 0.299 * above[:, :, 0] + 0.587 * above[:, :, 1] + 0.114 * above[:, :, 2]
        above_s = np.max(above, axis=2) - np.min(above, axis=2)
        above_m = (above_l > 210) & (above_s < 55)
        left_hits = (
            int(np.sum(text_mask[text_rows, :edge_px]))
            if (np.any(text_rows) and int(np.sum(above_m[:, :edge_px])) < 20)
            else 0
        )
        right_hits = (
            int(np.sum(text_mask[text_rows, iw - edge_px :]))
            if (np.any(text_rows) and int(np.sum(above_m[:, iw - edge_px :])) < 20)
            else 0
        )
        center_hits = int(np.sum(text_mask[:, int(iw * 0.25) : int(iw * 0.75)]))
        if (left_hits >= 12 or right_hits >= 12) and center_hits >= 120:
            pixel_clips.append(
                {
                    "ts": ts,
                    "left_edge_px": left_hits,
                    "right_edge_px": right_hits,
                    "center_px": center_hits,
                }
            )

    return {
        "subtitle_files_checked": len(sub_files),
        "ass_issues": ass_issues[:10],
        "srt_issues": srt_issues[:10],
        "pixel_edge_clips": pixel_clips[:10],
    }


def _phash_check(
    video_path: str, duration_sec: float, compare_video: Optional[str], tmp_dir: Path
) -> Dict[str, Any]:
    """Gate 3: Check frame diversity within video and similarity against a comparison video."""
    ff = find_binary("ffmpeg")
    hashes: List[int] = []
    for idx, frac in enumerate((0.15, 0.45, 0.75)):
        ts = max(0.05, min(duration_sec - 0.05, duration_sec * frac))
        jpg = tmp_dir / f"ph_{idx}.jpg"
        _run([ff, "-y", "-ss", f"{ts:.2f}", "-i", video_path, "-frames:v", "1", "-q:v", "3", str(jpg), "-loglevel", "error"])
        if jpg.exists():
            hashes.append(dhash64(jpg))

    internal_dists = [
        (hashes[i] ^ hashes[j]).bit_count()
        for i in range(len(hashes))
        for j in range(i + 1, len(hashes))
    ]
    min_internal_dist = min(internal_dists) if internal_dists else 64

    cross_min_dist: Optional[int] = None
    if compare_video and Path(compare_video).exists():
        c_info = _ffprobe_info(compare_video)
        c_dur = float(c_info.get("duration_sec") or 20.0)
        c_hashes: List[int] = []
        for idx, frac in enumerate((0.15, 0.45, 0.75)):
            jpg = tmp_dir / f"cph_{idx}.jpg"
            _run(
                [
                    ff,
                    "-y",
                    "-ss",
                    f"{max(0.05, min(c_dur - 0.05, c_dur * frac)):.2f}",
                    "-i",
                    compare_video,
                    "-frames:v",
                    "1",
                    "-q:v",
                    "3",
                    str(jpg),
                    "-loglevel",
                    "error",
                ]
            )
            if jpg.exists():
                c_hashes.append(dhash64(jpg))
        cross_dists = [(a ^ b).bit_count() for a in hashes for b in c_hashes]
        cross_min_dist = min(cross_dists) if cross_dists else None

    return {
        "min_internal_hamming_dist": min_internal_dist,
        "cross_video_min_hamming_dist": cross_min_dist,
        "slop_template_suspected": (min_internal_dist <= 3)
        or (cross_min_dist is not None and cross_min_dist <= 6),
    }


def _provenance_gate(video_dir: Path, zero_ai_images: bool) -> Dict[str, Any]:
    """Gate 6: Verify asset_manifest.json licensing & CC-BY attribution credits."""
    hard: List[str] = []
    warn: List[str] = []
    used: List[Path] = []
    for sub in ("images", "cinema_art", "scenes"):
        d = video_dir / sub
        if d.exists():
            used += [p for p in d.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")]

    man_path = video_dir / "asset_manifest.json"
    if not man_path.exists():
        if used:
            hard.append(
                f"Gate 6: asset_manifest.json missing for {len(used)} images (source/license unknown)."
            )
        return {"hard": hard, "warn": warn, "declared": 0, "used": len(used)}

    try:
        man = json.loads(man_path.read_text(encoding="utf-8"))
    except Exception as exc:
        hard.append(f"Gate 6: unreadable asset_manifest.json ({exc}).")
        return {"hard": hard, "warn": warn, "declared": 0, "used": len(used)}

    entries: Dict[str, Dict[str, Any]] = {}
    for e in man.get("assets", []):
        f = str(e.get("file") or "")
        if f:
            entries[f] = e
            entries[Path(f).name] = e

    desc = ""
    for cand in ("youtube_metadata.json", "metadata.json", "description.txt"):
        cp = video_dir / cand
        if cp.exists():
            desc += cp.read_text(encoding="utf-8", errors="replace")

    for p in used:
        e = entries.get(p.name)
        if not e:
            hard.append(f"Gate 6: {p.name} not declared in asset_manifest.json.")
            continue
        src = str(e.get("source", "")).lower()
        lic = str(e.get("license", "")).lower()
        title = str(e.get("origin_title", "")) + " " + str(e.get("origin_url", ""))
        if src != "ai_generated" and AI_NAME_PAT.search(title):
            hard.append(
                f"Gate 6: {p.name} origin looks AI-generated ('{title[:80]}') but declared source='{src}'."
            )
        if src == "ai_generated" and zero_ai_images:
            hard.append(
                f"Gate 6: {p.name} is AI-generated; active profile enforces zero AI images."
            )
        if src == "ai_generated" and not zero_ai_images:
            warn.append(
                f"Gate 6: {p.name} AI-generated -> disclose as altered/synthetic if photorealistic."
            )
        if src in ("wikimedia", "pexels", "pixabay", "unsplash", "stock") and not lic:
            hard.append(f"Gate 6: {p.name} from {src} has no license recorded.")
        if any(k in lic for k in ATTRIBUTION_LICENSES):
            credit = str(e.get("attribution", "")).strip()
            if not credit or credit[:25] not in desc:
                hard.append(
                    f"Gate 6: {p.name} is {lic} but attribution '{credit[:40]}' not found in upload description."
                )
        if "nc" in lic.split("-"):
            hard.append(f"Gate 6: {p.name} license {lic} forbids commercial use.")

    return {"hard": hard, "warn": warn, "declared": len(entries), "used": len(used)}


def _file_sig(p: Path) -> str:
    st = p.stat()
    return f"{st.st_size}:{int(st.st_mtime)}"


def _human_listen_gate(
    video_path: Path, wav_path: str, duration_sec: float, stt: Dict[str, Any], required: bool
) -> Dict[str, Any]:
    """Export short review clips when human listening sign-off is required."""
    so = video_path.parent / "human_listen_signoff.json"
    signed = False
    if so.exists():
        try:
            d = json.loads(so.read_text(encoding="utf-8"))
            signed = bool(d.get("approved")) and d.get("video_sig") == _file_sig(video_path)
        except Exception:
            signed = False

    clips_dir: Optional[str] = None
    if required and wav_path and Path(wav_path).exists():
        out = video_path.parent / "qc_listen"
        out.mkdir(exist_ok=True)
        clips_dir = str(out)
        ff = find_binary("ffmpeg")
        picks: List[Tuple[str, float]] = [("start", 0.0)]
        if duration_sec > 20.0:
            picks.append(("mid", max(0.0, duration_sec / 2.0 - 10.0)))
        if stt.get("worst_window"):
            picks.append(("worst_stt", float(stt["worst_window"]["start_sec"])))
        for lbl, s0 in picks:
            _run(
                [
                    ff,
                    "-y",
                    "-ss",
                    f"{s0:.2f}",
                    "-t",
                    "20",
                    "-i",
                    wav_path,
                    "-ar",
                    "48000",
                    "-ac",
                    "1",
                    str(out / f"listen_{lbl}_{int(s0):04d}s.wav"),
                    "-loglevel",
                    "error",
                ]
            )

    return {
        "required": required,
        "signed_off": signed,
        "clips_dir": clips_dir,
        "audio_verified_by": "human"
        if signed
        else "machine_only (waveform/EBUR128 + optional MOS/STT)",
    }


def run_qc(
    video_path: str,
    profile: str = "youtube_long",
    target_lufs: Optional[float] = None,
    compare_video: Optional[str] = None,
    script_path: Optional[str] = None,
    lang: str = "en",
    max_f0_hz: Optional[float] = None,
    zero_ai_images: Optional[bool] = None,
    require_human_listen: Optional[bool] = None,
    whisper_model: str = "small",
    check_occluders: bool = False,
) -> Dict[str, Any]:
    """Run all 6 forensic QC layers and return a structured JSON-serializable report."""
    vp = Path(video_path)
    if not vp.exists():
        return {"video": video_path, "verdict": "REJECTED", "hard_fails": ["Missing video file"]}

    prof = PROFILES.get(profile, PROFILES["youtube_long"])
    eff_lufs = float(prof["target_lufs"] if target_lufs is None else target_lufs)
    eff_f0 = prof["max_f0_hz"] if max_f0_hz is None else max_f0_hz
    eff_zero_ai = bool(prof["zero_ai_images"] if zero_ai_images is None else zero_ai_images)
    eff_listen = bool(
        prof["require_human_listen"] if require_human_listen is None else require_human_listen
    )

    with tempfile.TemporaryDirectory(prefix="picky_qc_") as td:
        tmp_dir = Path(td)
        probe = _ffprobe_info(str(vp))
        if not probe.get("valid"):
            return {
                "video": str(vp),
                "verdict": "REJECTED",
                "upload_allowed": False,
                "hard_fails": [
                    f"Gate 4: Invalid/corrupted video stream ({probe.get('error', 'stream error')})."
                ],
                "probe": probe,
            }

        dur = float(probe["duration_sec"])
        ebur = _ebur128(str(vp))
        hygiene = _broadcast_hygiene(str(vp))
        wave = _waveform_forensics(str(vp), tmp_dir)
        pitch = _pitch_consistency_gate(wave["wav_48k"], vp.parent, dur, eff_f0)
        mos = _perceptual_mos(wave["wav_48k"], dur, tmp_dir)
        sttw = _stt_multiwindow_gate(
            wave["wav_48k"], vp.parent, script_path, dur, tmp_dir, lang=lang, whisper_model=whisper_model
        )
        exp3b = _visual_exposure_gate(str(vp), vp.parent, dur, tmp_dir)
        occ = _occlusion_gate(str(vp), vp.parent, dur, tmp_dir, force_check=check_occluders)
        sub3d = _subtitle_safe_margin_gate(str(vp), vp.parent, probe, tmp_dir)
        phash = _phash_check(str(vp), dur, compare_video, tmp_dir)
        listen = _human_listen_gate(vp, wave["wav_48k"], dur, sttw, eff_listen)

    prov = _provenance_gate(vp.parent, eff_zero_ai)

    hard_fails: List[str] = []
    warnings: List[str] = []
    pending: List[str] = []

    if hygiene["black_intervals"]:
        hard_fails.append(f"Gate 4: Unexpected black frames {hygiene['black_intervals']}.")
    if hygiene["freeze_gt_8s"]:
        hard_fails.append(f"Gate 4: Frozen frames > 8s {hygiene['freeze_gt_8s']}.")

    if wave["has_audio"]:
        if wave["crest_factor_db"] < 8.0:
            hard_fails.append(
                f"Gate 2: Over-compressed audio (Crest Factor {wave['crest_factor_db']} dB < 8.0 dB)."
            )
        if wave["clip_ratio"] > 0.001 or ebur["true_peak_dbfs"] > -0.2:
            hard_fails.append(
                f"Gate 2: Audio clipping (True Peak {ebur['true_peak_dbfs']} dBFS, clip_ratio={wave['clip_ratio']})."
            )
        if wave["clicks_60s"] >= 25 or wave["clicks_total"] >= 150:
            hard_fails.append(
                f"Gate 2: Digital clicks/pops (60s={wave['clicks_60s']}, total={wave['clicks_total']})."
            )
        if wave["bass_80_300hz_ratio"] > 0.65:
            hard_fails.append(
                f"Gate 2: Muddy/boomy 80-300Hz bass ({wave['bass_80_300hz_ratio']} > 0.65)."
            )
        if wave["volume_jumps_gt_10db"]:
            warnings.append(f"Gate 2: Volume jumps > 10 dB: {wave['volume_jumps_gt_10db']}.")
        if abs(ebur["integrated_lufs"] - eff_lufs) > 1.5:
            warnings.append(
                f"Gate 2: LUFS {ebur['integrated_lufs']} outside target {eff_lufs} ± 1.5."
            )

    if pitch.get("drift_hits"):
        hits_fmt = [
            (h["ts_mmss"], f"{h['f0_med_hz']}Hz") for h in pitch["drift_hits"][:6]
        ]
        hard_fails.append(f"Gate 2B: Speaker pitch drift (>{eff_f0} Hz) at {hits_fmt}.")

    if mos.get("checked") and mos.get("average"):
        avg_mos = mos["average"]
        nisqa_ov = avg_mos.get("nisqa_mos", avg_mos.get("nisqa", 3.5))
        dns_ov = avg_mos.get("dnsmos_ovrl", avg_mos.get("dnsmos", 3.5))
        if nisqa_ov < 2.6 or dns_ov < 2.4:
            hard_fails.append(
                f"Gate 1: Poor perceptual speech MOS (NISQA={nisqa_ov}, DNSMOS={dns_ov})."
            )
    elif mos.get("reason"):
        warnings.append(f"Gate 1 (optional MOS): skipped — {mos['reason']}.")

    if sttw.get("checked") and sttw.get("min_similarity") is not None:
        if sttw["min_similarity"] < 0.40:
            ww = sttw["worst_window"]
            hard_fails.append(
                f"Gate 1B: Low STT similarity @ {ww['start_sec']}s (sim={sttw['min_similarity']})."
            )
        elif sttw["min_similarity"] < 0.55:
            ww = sttw["worst_window"]
            warnings.append(
                f"Gate 1B: Weak STT window @ {ww['start_sec']}s (sim={sttw['min_similarity']})."
            )
        if sttw.get("script_words_per_sec") is not None and sttw["script_words_per_sec"] < 1.85:
            hard_fails.append(
                f"Gate 1C: Slow narration ({sttw['script_words_per_sec']} words/sec < 1.85)."
            )
    elif sttw.get("reason"):
        warnings.append(f"Gate 1B (optional STT): skipped — {sttw['reason']}.")

    if exp3b["whiteout_hits"]:
        hard_fails.append(f"Gate 3B: Overexposed whiteout at {exp3b['whiteout_hits'][:3]}.")
    if exp3b["blocked_camera_hits"]:
        hard_fails.append(f"Gate 3B: Blocked-camera dark center at {exp3b['blocked_camera_hits'][:3]}.")
    if occ["occluder_hits"]:
        hard_fails.append(
            f"Gate 3C: Foreground occluder at {[h['source'] for h in occ['occluder_hits'][:4]]}."
        )
    if sub3d["ass_issues"] or sub3d["srt_issues"] or sub3d["pixel_edge_clips"]:
        hard_fails.append(
            f"Gate 3D: Subtitle clipping/unsafe margin: ass={sub3d['ass_issues'][:2]}, "
            f"srt={sub3d['srt_issues'][:2]}, pixel_clips={sub3d['pixel_edge_clips'][:3]}."
        )
    if phash["slop_template_suspected"]:
        hard_fails.append(f"Gate 3: Anti-template dHash check failed ({phash}).")

    hard_fails.extend(prov["hard"])
    warnings.extend(prov["warn"])

    if listen["required"] and not listen["signed_off"]:
        pending.append(f"Gate 0: human listen sign-off required -> clips in {listen['clips_dir']}.")

    if hard_fails:
        verdict = "REJECTED"
    elif pending:
        verdict = "PENDING_REVIEW"
    else:
        verdict = "PASS_WITH_NOTES" if warnings else "APPROVED"

    return {
        "video": str(vp),
        "profile": profile,
        "verdict": verdict,
        "upload_allowed": verdict in ("APPROVED", "PASS_WITH_NOTES"),
        "hard_fails": hard_fails,
        "pending": pending,
        "warnings": warnings,
        "audio_verified_by": listen["audio_verified_by"],
        "probe": probe,
        "ebur128": ebur,
        "hygiene": hygiene,
        "waveform": {k: v for k, v in wave.items() if k != "wav_48k"},
        "perceptual_mos": mos,
        "pitch_consistency": pitch,
        "stt_multiwindow": sttw,
        "visual_exposure": exp3b,
        "occlusion": occ,
        "subtitle_margins": sub3d,
        "phash": phash,
        "provenance": prov,
        "human_listen": listen,
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="picky-qc",
        description="Forensic anti-AI-slop quality control for rendered videos.",
    )
    ap.add_argument("--video", required=True, help="Path to the rendered video file (MP4/MOV/MKV).")
    ap.add_argument(
        "--profile",
        choices=sorted(PROFILES.keys()),
        default="youtube_long",
        help="Preset QC profile (default: youtube_long).",
    )
    ap.add_argument("--script", help="Optional JSON script file for STT alignment checks.")
    ap.add_argument("--compare-video", help="Optional reference video for cross-video dHash similarity.")
    ap.add_argument("--target-lufs", type=float, help="Override target integrated loudness (LUFS).")
    ap.add_argument("--lang", default="en", help="Language code for optional STT check (default: en).")
    ap.add_argument("--whisper-model", default="small", help="faster-whisper model name (default: small).")
    ap.add_argument("--max-f0-hz", type=float, help="Override speaker F0 pitch ceiling in Hz (requires librosa).")
    ap.add_argument("--zero-ai-images", action="store_true", help="Fail if asset_manifest.json lists ai_generated assets.")
    ap.add_argument("--require-human-listen", action="store_true", help="Require human_listen_signoff.json for approval.")
    ap.add_argument("--check-occluders", action="store_true", help="Force Gate 3C occluder check even without blender_clips/.")
    ap.add_argument("--out-json", help="Write full JSON report to this path.")
    ap.add_argument("--no-fail-exit", action="store_true", help="Always exit 0 even when verdict is REJECTED.")
    args = ap.parse_args(argv)

    res = run_qc(
        video_path=args.video,
        profile=args.profile,
        target_lufs=args.target_lufs,
        compare_video=args.compare_video,
        script_path=args.script,
        lang=args.lang,
        max_f0_hz=args.max_f0_hz,
        zero_ai_images=True if args.zero_ai_images else None,
        require_human_listen=True if args.require_human_listen else None,
        whisper_model=args.whisper_model,
        check_occluders=args.check_occluders,
    )
    out = json.dumps(res, indent=2, ensure_ascii=False)
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(out, encoding="utf-8")
    print(out)
    if not args.no_fail_exit and res.get("verdict") == "REJECTED":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
