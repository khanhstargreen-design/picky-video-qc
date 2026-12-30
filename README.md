<div align="center">

# `picky-video-qc`

**Stop shipping AI video slop — a `$0`, local 6-gate forensic QC linter for AI-generated YouTube & Shorts videos.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![API Spend: $0.00](https://img.shields.io/badge/API%20Spend-%240.00%20(100%25%20Local)-brightgreen.svg)](#why-picky-video-qc)
[![FFmpeg + ONNX](https://img.shields.io/badge/Engine-FFmpeg%20%2B%20ONNX%20%2B%20Whisper-orange.svg)](#the-6-forensic-layers)

*Think `eslint` + `pytest`, but for rendered `.mp4` files before they ever touch YouTube Studio.*

</div>

---

## Why `picky-video-qc`?

There are thousands of open-source repos that **generate** AI videos, TTS voiceovers, and automated Shorts. Almost none of them **audit and block broken renders** before upload.

If you run an automated or semi-automated video pipeline in 2026, you already know what slips past naive `ffmpeg` exit-code checks:

1. **YouTube's *Inauthentic & Repetitive Content* Demonetization Policy:** Static slideshow frames, recycled visual templates, and frozen Ken Burns loops get channels flagged or throttled in seed pools—even when the script is great.
2. **Zero-Shot Voice Clone Pitch-Drift:** Local neural TTS models (XTTS, Qwen-TTS, F5-TTS, CosyVoice, Fish-Speech) sound studio-grade on sentence #1, then randomly jump an octave (`>155 Hz` pitch spike), swallow words at minute 14, or emit 2nd-order digital boundary clicks between stitched WAV chunks.
3. **Silent Render Disasters:** Blown-out 3D/shader whiteouts, camera-clipping occluders, clipped subtitle margins covered by the YouTube Shorts UI, `-24 LUFS` whisper-quiet mixes, or missing CC-BY asset attribution credits.

**`picky-video-qc` sits at the final mile of your render pipeline.** It runs **100% locally on CPU/GPU for `$0.00` per video** (no cloud LLM vision bills, no paid audio APIs), returns a deterministic `APPROVED`, `PASS_WITH_NOTES`, `PENDING_REVIEW`, or `REJECTED` JSON verdict (`upload_allowed: true | false`), and exits non-zero on hard failures so broken videos never go live.

---

## Quickstart (3 Commands)

> **Prerequisites:** Python `3.9+` and `ffmpeg` / `ffprobe` available on your `PATH`.

```bash
git clone https://github.com/khanhstargreen-design/picky-video-qc.git && cd picky-video-qc
pip install -e .
picky-qc --video demo.mp4 --profile youtube_short
```

Validate narration accuracy against your source JSON script, lock speaker pitch, and check cross-video template reuse:

```bash
picky-qc \
  --video renders/ep03_final.mp4 \
  --profile documentary \
  --script scripts/ep03_script.json \
  --compare-video renders/ep02_final.mp4 \
  --out-json reports/ep03_qc_report.json
```

---

## The 6 Forensic Layers

Every video is audited across **six independent forensic layers** (mapped directly to deterministic gate codes in `hard_fails` and JSON output keys):

| Layer & Gate Codes | JSON Report Keys | What It Measures Locally (`$0.00`) | Hard-Fail Trigger (Default Thresholds) |
| :--- | :--- | :--- | :--- |
| **1. Audio Forensics & Loudness**<br>(`Gate 1` / `Gate 2`) | `ebur128`, `waveform`, `perceptual_mos` | EBU R128 Integrated LUFS / LRA / True Peak, `f32le` 48kHz Crest Factor, 2nd-order digital click derivative (`\|x[n+1] - 2x[n] + x[n-1]\|`), 80–300 Hz bass-mud FFT ratio, dead silences (`>2.0s`), plus optional ONNX `NISQA` & `DNSMOS` (`[audio]`). | `Crest Factor < 8.0 dB`, `True Peak > -0.2 dBFS`, `clip_ratio > 0.001`, `clicks_60s >= 25` (`total >= 150`), `bass_80_300hz_ratio > 0.65`, or `NISQA < 2.6` / `DNSMOS < 2.4`. |
| **2. Voice Pitch-Drift Guard**<br>(`Gate 2B`) | `pitch_consistency` | Timeline-aligned or 4s sliding-window fundamental frequency (`F0` median via `librosa.yin`, `[audio]`) to catch neural TTS gender/octave hallucinations mid-video. | Any voiced segment `>= 1.5s` exceeding `max_f0_hz` (e.g., `> 155.0 Hz` in `documentary` profile or `--max-f0-hz`). |
| **3. Multi-Window STT Sync**<br>(`Gate 1B` / `Gate 1C`) | `stt_multiwindow` | Slices distributed 45s audio windows across the full duration, transcribes locally via `faster-whisper` (`[stt]`), and diffs against `voice_timeline.json` or `--script` JSON + words/sec pacing. | Any window STT-to-script similarity `< 0.40` (garbled/hallucinated TTS) or dragged pacing `< 1.85 words/sec`. |
| **4. dHash/pHash Anti-Slop & Hygiene**<br>(`Gate 3` / `Gate 4`) | `probe`, `hygiene`, `phash` | `ffprobe` stream integrity, `blackdetect (>=0.5s)`, `freezedetect (>8.0s)`, and 64-bit `dHash` Hamming distance across internal frames and against `--compare-video`. | Corrupted stream, black intervals, frozen frames `> 8s`, or static/recycled PowerPoint-style template (`slop_template_suspected: true`). |
| **5. Whiteout, Occluder & Safe-Zone**<br>(`Gate 3B` / `Gate 3C` / `Gate 3D`) | `visual_exposure`, `occlusion`, `subtitle_margins` | Multi-frame luminance scan for blown-out whiteouts and dark blocked centers, 3D foreground lens occluder blob detection (`scipy`, `[audio]`), and `.ass`/`.srt`/burned-in pixel-edge subtitle clipping checks. | Overexposed whiteout (`>22%` pixels `luma > 240`), blocked center (`>96%` MP4 / `>68%` 3D clip `luma < 18`), foreground lens occluder, or unsafe subtitle margins. |
| **6. Asset License & Provenance**<br>(`Gate 6`) | `provenance` | Audits `asset_manifest.json` licensing, verifies CC-BY / CC-BY-SA attribution credits in `youtube_metadata.json`, and enforces `--zero-ai-images` when enabled. | Undeclared/missing license fields, missing CC-BY attribution in upload description, or AI-generated imagery under `zero_ai_images=True`. |

---

## Built-In Profiles (`--profile`)

Pass one of the 4 built-in presets in `picky_video_qc.cli.PROFILES` (or override any threshold via CLI flags):

- **`youtube_long`** *(default)*: Targets `-14.5 LUFS` long-form broadcast loudness with full stream hygiene, waveform forensics, exposure/margin checks, and provenance validation.
- **`youtube_short`**: Targets punchier `-14.0 LUFS` mobile loudness and vertical `9:16` subtitle edge/margin safety (`<= 34` chars/line SRT & burned-in edge guard).
- **`documentary`**: Strict factual documentary preset — targets `-14.5 LUFS`, locks baritone narrator pitch ceiling at `max_f0_hz = 155.0 Hz`, and enforces `zero_ai_images = True` archival provenance.
- **`custom`**: Baseline `-14.5 LUFS` profile meant for combining granular CLI overrides (`--target-lufs`, `--max-f0-hz`, `--zero-ai-images`, `--check-occluders`, `--require-human-listen`).

---

## Verdict Output: `REJECTED` vs `APPROVED`

`picky-qc` emits clean, machine-readable JSON (and exits with code `1` on `REJECTED` unless `--no-fail-exit` is set).

### 1. Example `REJECTED` Output (Caught Before Upload!)

```json
{
  "video": "renders/short_candidate_v1.mp4",
  "profile": "documentary",
  "verdict": "REJECTED",
  "upload_allowed": false,
  "hard_fails": [
    "Gate 2B: Speaker pitch drift (>155.0 Hz) at [('0:14', '184.6Hz')].",
    "Gate 1B: Low STT similarity @ 0.0s (sim=0.342).",
    "Gate 3: Anti-template dHash check failed ({'slop_template_suspected': True})."
  ],
  "pending": [],
  "warnings": [
    "Gate 2: LUFS -17.4 outside target -14.5 ± 1.5."
  ]
}
```

### 2. Example `APPROVED` Output (Cleared for Publishing)

```json
{
  "video": "renders/short_candidate_v2.mp4",
  "profile": "youtube_short",
  "verdict": "APPROVED",
  "upload_allowed": true,
  "hard_fails": [],
  "pending": [],
  "warnings": [],
  "audio_verified_by": "machine_only (NISQA/DNSMOS/waveform/multi-window STT)",
  "ebur128": {
    "integrated_lufs": -14.1,
    "lra_lu": 2.4,
    "true_peak_dbfs": -1.2
  },
  "waveform": {
    "has_audio": true,
    "rms_db": -16.2,
    "sample_peak_db": -1.24,
    "crest_factor_db": 14.96,
    "clip_ratio": 0.0,
    "clicks_60s": 0,
    "clicks_total": 0,
    "bass_80_300hz_ratio": 0.412,
    "volume_jumps_gt_10db": [],
    "dead_silences_gt_2s": []
  }
}
```

*(See [`examples/sample_report.json`](examples/sample_report.json) for a complete, full-schema output matching `picky_video_qc.run_qc`.)*

---

## Using `picky-video-qc` as a Python Publish Guard

Drop 5 lines in front of your YouTube Data API or Playwright/CDP uploader so a bad render can **never** go live:

```python
from picky_video_qc import run_qc

report = run_qc(
    video_path="renders/episode_12.mp4",
    profile="documentary",
    script_path="scripts/episode_12.json",
)

if not report["upload_allowed"]:
    raise RuntimeError("Upload blocked by picky-video-qc:\n" + "\n".join(report["hard_fails"]))
```

---

## Optional Deep-Forensics Extras (`pyproject.toml`)

Out of the box, `picky-video-qc` keeps core dependencies ultra-light (`numpy`, `Pillow`, `soundfile` + system `ffmpeg`) so it installs in seconds anywhere. Unlock optional neural STT, pitch-drift, 3D occluder, and ONNX perceptual MOS checks locally:

```bash
# Enable multi-window local Whisper STT alignment (faster-whisper)
pip install -e ".[stt]"

# Enable F0 pitch-drift (librosa), 3D occluder (scipy) & ONNX NISQA/DNSMOS (speechonnxmetrics)
pip install -e ".[audio]"

# Or install everything at once (stt + audio) and run the test suite
pip install -e ".[all,dev]"
pytest
```

---

## Philosophy

- **Zero Cloud Tax (`$0.00`):** Quality control runs on every single render and re-render. If QC costs `$0.50` of multimodal tokens per 25-minute video, developers turn QC off. Local DSP + perceptual hashing + compact ONNX/Whisper models cost `$0.00`.
- **Shift-Left & Fail-Closed:** An automated media pipeline should treat a corrupted audio splice or a frozen frame with the exact same severity a compiler treats a syntax error.
- **Human Ears Where They Matter (`--require-human-listen`):** When enabled for new voice profiles or series pilots, `picky-video-qc` automatically slices 20-second `.wav` audit clips (`start`, `mid`, and `worst_stt` window) into `qc_listen/` so a human reviewer checks 20 seconds instead of 30 minutes.

---

## License

Released under the [MIT License](LICENSE). Contributions, new forensic gates, and profile presets are welcome!
