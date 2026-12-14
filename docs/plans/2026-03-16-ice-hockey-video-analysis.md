# Ice Hockey Video Analysis System — Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a pipeline that takes single-camera full-rink ice hockey game video, automatically detects game events, builds player profiles, and outputs structured game data for highlight clipping and statistical reports.

**Architecture:** Three-layer pipeline — Audio/Visual perception layer extracts raw signals (whistle timestamps, frame snapshots, player features); Cognitive layer (Gemini Flash) interprets signals into structured events and player identities; Application layer consumes event data to produce highlight reels and stat reports. The system uses an adaptive analysis strategy: audio marks breakpoints, visual analysis only runs around those breakpoints to minimize API cost.

**Tech Stack:** Python 3.11+, ffmpeg (audio/video extraction), librosa or scipy (audio signal detection), Google Gemini 3 Flash API (multimodal analysis), asyncio (pipeline orchestration)

**Cost Target:** < $2 per game (60 min)

---

## System Architecture Overview

```
┌─────────────────────────────────────────────────────┐
│                   Input: game.mp4                    │
│              (single camera, full rink)              │
└──────────┬──────────────────────┬────────────────────┘
           │                      │
     ┌─────▼─────┐         ┌─────▼─────┐
     │ Audio Track│         │Video Track │
     │  (ffmpeg)  │         │  (ffmpeg)  │
     └─────┬─────┘         └─────┬─────┘
           │                      │
     ┌─────▼──────────┐          │
     │ Audio Detector  │          │
     │ - whistle       │          │
     │ - horn/buzzer   │          │
     │ - crowd noise   │          │
     └─────┬──────────┘          │
           │                      │
           │  audio_events[]      │
           │  (timestamps)        │
           │                      │
     ┌─────▼──────────────────────▼────┐
     │     Smart Frame Sampler         │
     │  - around audio events: 5 FPS  │
     │  - background: 0.5 FPS          │
     └─────────────┬──────────────────┘
                   │ frames[]
                   │
     ┌─────────────▼──────────────────┐
     │      Gemini Analysis Layer      │
     │  - event classification         │
     │  - player feature extraction    │
     │  - zone detection               │
     └──────┬─────────────┬───────────┘
            │             │
     ┌──────▼─────┐ ┌────▼──────────┐
     │ Event Store │ │ Player Registry│
     │ (timeline)  │ │ (累积建档)     │
     └──────┬─────┘ └────┬──────────┘
            │             │
     ┌──────▼─────────────▼───────────┐
     │        Application Layer        │
     │                                 │
     │  ┌───────────┐ ┌─────────────┐ │
     │  │ Highlight  │ │ Stats Report│ │
     │  │ Clipper    │ │ Generator   │ │
     │  └───────────┘ └─────────────┘ │
     └─────────────────────────────────┘
```

---

## Data Schemas

### Event Schema

```json
{
  "type": "period_start | period_end | stoppage | faceoff | goal | penalty_start | penalty_end | shot | save",
  "timestamp": "MM:SS.s",
  "period": 1,
  "team": "home | away | null",
  "confidence": 0.0-1.0,
  "details": {}
}
```

Event type-specific details:

| type | details |
|------|---------|
| faceoff | `{ "location": "center \| home_left_circle \| home_right_circle \| away_left_circle \| away_right_circle" }` |
| goal | `{ "score_after": { "home": 1, "away": 0 }, "assists": [] }` |
| penalty_start | `{ "situation": "5v4 \| 5v3 \| 4v3" }` |
| penalty_end | `{ "situation": "5v5 \| 5v4" }` |
| shot | `{ "confidence": 0.6 }` |
| save | `{ "confidence": 0.7 }` |

### Player Schema

```json
{
  "player_id": "home_p1",
  "team": "home",
  "features": {
    "jersey_number": { "value": 17, "confidence": 0.9 },
    "helmet_color": "black",
    "gloves_color": "red",
    "pants_color": "blue",
    "shin_guard_color": "blue",
    "stick_color": "yellow_blade",
    "body_type": "tall_slim",
    "skating_style": "wide_stance"
  },
  "first_seen": "00:32.0",
  "confirmed": true
}
```

Key principles:
- **信息只增不减** — 每次观测到新特征就补全到档案
- **背号不是必须的** — 通过多特征组合也可以建立唯一标识
- **回溯关联** — 一旦背号确认，之前通过特征匹配的 sighting 自动关联

### Sighting Schema

```json
{
  "timestamp": "03:15.0",
  "period": 1,
  "player_id": "home_p1",
  "match_method": "gloves_color+body_type",
  "confidence": 0.6
}
```

### Zone Stats Schema

```json
{
  "period": 1,
  "interval_start": "00:00",
  "interval_end": "05:00",
  "home_attack_pct": 0.62,
  "away_attack_pct": 0.38
}
```

### Game Schema (top-level output)

```json
{
  "game": {
    "date": "2026-03-15",
    "teams": {
      "home": { "name": "...", "jersey_color": "blue" },
      "away": { "name": "...", "jersey_color": "white" }
    }
  },
  "players": { "home": [], "away": [] },
  "events": [],
  "zone_stats": [],
  "sightings": []
}
```

---

## Event Detection Logic

The core insight: **detect events from state changes, not from recognizing actions**.

| Event | Detection Signal | NOT this |
|-------|-----------------|----------|
| Period Start | horn + faceoff at center circle | "game begins" |
| Period End | horn + no faceoff within 60s + no player activity | "period clock runs out" |
| Goal | next faceoff location is center circle | "ball enters net" |
| Penalty Start | player count on one side drops (5v4, 5v3) | "referee hand signal" |
| Penalty End | player count returns to equal | "player exits penalty box" |
| Stoppage | whistle sound detected | "play stops" |
| Faceoff | two players face-to-face at a circle dot | "referee drops puck" |
| Shot (low confidence) | shooting motion toward goal direction | n/a |
| Save (low confidence) | goalie blocking motion | n/a |

### Faceoff Location Mapping

```
         ┌──────────────────────────────────────────┐
         │                                          │
         │  (away_left)           (away_right)      │
         │      ○                     ○             │
         │                                          │
    ═════│═══════════ blue line ═════════════════════│
         │                                          │
         │                 ○ center                 │
         │                                          │
    ═════│═══════════ blue line ═════════════════════│
         │                                          │
         │  (home_left)           (home_right)      │
         │      ○                     ○             │
         │                                          │
         └──────────────────────────────────────────┘
```

Center circle faceoff after stoppage → implies a goal was scored.

---

## File Structure

```
icehockey/
├── src/
│   ├── __init__.py
│   ├── config.py                  # Global config, paths, API keys, thresholds
│   ├── pipeline.py                # Main orchestrator: ties all stages together
│   │
│   ├── extraction/
│   │   ├── __init__.py
│   │   ├── audio.py               # ffmpeg audio extraction + audio event detection
│   │   └── video.py               # ffmpeg frame extraction (smart sampler)
│   │
│   ├── analysis/
│   │   ├── __init__.py
│   │   ├── gemini_client.py       # Gemini API wrapper (upload, prompt, parse)
│   │   ├── event_detector.py      # State machine: raw Gemini output → typed events
│   │   ├── player_registry.py     # Player accumulative profiling
│   │   └── zone_tracker.py        # Attack/defense zone time ratio
│   │
│   ├── output/
│   │   ├── __init__.py
│   │   ├── highlight_clipper.py   # ffmpeg auto-clip based on event timestamps
│   │   └── stats_report.py        # Game summary, per-period stats, zone charts
│   │
│   └── schemas/
│       ├── __init__.py
│       └── models.py              # Pydantic models for all schemas above
│
├── tests/
│   ├── __init__.py
│   ├── test_audio_detection.py
│   ├── test_frame_extraction.py
│   ├── test_event_detector.py
│   ├── test_player_registry.py
│   ├── test_zone_tracker.py
│   ├── test_highlight_clipper.py
│   ├── test_stats_report.py
│   └── fixtures/                  # Short test audio/video clips
│
├── docs/
│   └── plans/
│       └── 2026-03-16-ice-hockey-video-analysis.md  # This file
│
├── pyproject.toml
└── README.md
```

---

## Chunk 1: Foundation — Schemas, Config, Audio Detection

### Task 1: Project Setup

**Files:**
- Create: `pyproject.toml`
- Create: `src/__init__.py`
- Create: `src/config.py`

- [ ] **Step 1: Initialize project with pyproject.toml**

```toml
[project]
name = "icehockey"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
    "google-genai>=1.0",
    "pydantic>=2.0",
    "scipy>=1.11",
    "librosa>=0.10",
    "numpy>=1.24",
]

[project.optional-dependencies]
dev = ["pytest>=7.0", "pytest-asyncio>=0.21"]
```

- [ ] **Step 2: Create config.py**

```python
from pathlib import Path
from dataclasses import dataclass

@dataclass
class Config:
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3-flash"

    # Audio detection thresholds
    whistle_min_freq: int = 2000       # Hz
    whistle_max_freq: int = 5000       # Hz
    horn_min_freq: int = 200           # Hz
    horn_max_freq: int = 800           # Hz
    audio_energy_threshold: float = 0.7

    # Frame sampling
    event_fps: int = 5                 # FPS around detected audio events
    background_fps: float = 0.5        # FPS during quiet periods
    event_window_seconds: int = 10     # seconds before/after audio event to sample

    # Period detection
    period_end_silence_seconds: int = 60

    # Paths
    work_dir: Path = Path("./work")
    output_dir: Path = Path("./output")
```

- [ ] **Step 3: Install dependencies and verify**

```bash
pip install -e ".[dev]"
python -c "from src.config import Config; print(Config())"
```

- [ ] **Step 4: Commit**

```bash
git init
git add pyproject.toml src/__init__.py src/config.py
git commit -m "chore: project setup with config and dependencies"
```

---

### Task 2: Pydantic Schemas

**Files:**
- Create: `src/schemas/__init__.py`
- Create: `src/schemas/models.py`
- Test: `tests/test_schemas.py`

- [ ] **Step 1: Write test for schema validation**

```python
# tests/test_schemas.py
import pytest
from src.schemas.models import (
    Event, FaceoffDetails, GoalDetails, PenaltyStartDetails,
    Player, PlayerFeatures, Sighting, ZoneStat, Game, GameMeta, Team
)

def test_faceoff_event():
    e = Event(
        type="faceoff",
        timestamp="02:30.0",
        period=1,
        details=FaceoffDetails(location="center")
    )
    assert e.type == "faceoff"
    assert e.details.location == "center"

def test_goal_event():
    e = Event(
        type="goal",
        timestamp="12:33.4",
        period=1,
        team="home",
        details=GoalDetails(score_after={"home": 1, "away": 0})
    )
    assert e.details.score_after["home"] == 1

def test_player_features_partial():
    """Player can be created with partial features"""
    f = PlayerFeatures(helmet_color="black", gloves_color="red")
    assert f.jersey_number is None
    assert f.helmet_color == "black"

def test_player_accumulation():
    """Features can be updated incrementally"""
    f = PlayerFeatures(helmet_color="black")
    f.jersey_number = {"value": 17, "confidence": 0.9}
    assert f.jersey_number["value"] == 17

def test_zone_stat():
    z = ZoneStat(
        period=1,
        interval_start="00:00",
        interval_end="05:00",
        home_attack_pct=0.62,
        away_attack_pct=0.38
    )
    assert z.home_attack_pct + z.away_attack_pct == pytest.approx(1.0)
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_schemas.py -v
```
Expected: FAIL — modules don't exist yet

- [ ] **Step 3: Implement Pydantic models**

```python
# src/schemas/models.py
from __future__ import annotations
from pydantic import BaseModel
from typing import Optional

class FaceoffDetails(BaseModel):
    location: str  # center, home_left_circle, home_right_circle, away_left_circle, away_right_circle

class GoalDetails(BaseModel):
    score_after: dict[str, int]
    assists: list[str] = []

class PenaltyStartDetails(BaseModel):
    situation: str  # 5v4, 5v3, 4v3

class PenaltyEndDetails(BaseModel):
    situation: str  # 5v5, 5v4

class ShotDetails(BaseModel):
    confidence: float = 0.5

class SaveDetails(BaseModel):
    confidence: float = 0.5

class Event(BaseModel):
    type: str  # period_start, period_end, stoppage, faceoff, goal, penalty_start, penalty_end, shot, save
    timestamp: str
    period: int
    team: Optional[str] = None
    confidence: float = 1.0
    details: Optional[FaceoffDetails | GoalDetails | PenaltyStartDetails | PenaltyEndDetails | ShotDetails | SaveDetails] = None

class JerseyNumber(BaseModel):
    value: Optional[int] = None
    confidence: float = 0.0

class PlayerFeatures(BaseModel):
    jersey_number: Optional[dict] = None  # {"value": 17, "confidence": 0.9}
    helmet_color: Optional[str] = None
    gloves_color: Optional[str] = None
    pants_color: Optional[str] = None
    shin_guard_color: Optional[str] = None
    stick_color: Optional[str] = None
    body_type: Optional[str] = None
    skating_style: Optional[str] = None

class Player(BaseModel):
    player_id: str
    team: str
    features: PlayerFeatures
    first_seen: str
    confirmed: bool = False

class Sighting(BaseModel):
    timestamp: str
    period: int
    player_id: str
    match_method: str
    confidence: float

class ZoneStat(BaseModel):
    period: int
    interval_start: str
    interval_end: str
    home_attack_pct: float
    away_attack_pct: float

class Team(BaseModel):
    name: str
    jersey_color: str

class GameMeta(BaseModel):
    date: str
    teams: dict[str, Team]

class Game(BaseModel):
    game: GameMeta
    players: dict[str, list[Player]] = {"home": [], "away": []}
    events: list[Event] = []
    zone_stats: list[ZoneStat] = []
    sightings: list[Sighting] = []
```

- [ ] **Step 4: Run tests and verify pass**

```bash
pytest tests/test_schemas.py -v
```
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add src/schemas/ tests/test_schemas.py
git commit -m "feat: add pydantic data schemas for events, players, zones"
```

---

### Task 3: Audio Event Detection

**Files:**
- Create: `src/extraction/__init__.py`
- Create: `src/extraction/audio.py`
- Test: `tests/test_audio_detection.py`
- Test fixtures: `tests/fixtures/` (generate synthetic test audio)

- [ ] **Step 1: Write test for audio extraction and whistle/horn detection**

```python
# tests/test_audio_detection.py
import numpy as np
import pytest
from src.extraction.audio import extract_audio, detect_whistles, detect_horns, detect_audio_events

def make_sine_wave(freq, duration, sample_rate=22050):
    """Generate a sine wave at given frequency"""
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    return (np.sin(2 * np.pi * freq * t) * 0.8).astype(np.float32)

def make_silence(duration, sample_rate=22050):
    return np.zeros(int(sample_rate * duration), dtype=np.float32)

def test_detect_whistle():
    """A 3kHz tone should be detected as a whistle"""
    sr = 22050
    audio = np.concatenate([
        make_silence(2.0, sr),          # 0-2s silence
        make_sine_wave(3000, 0.5, sr),  # 2-2.5s whistle
        make_silence(2.0, sr),          # 2.5-4.5s silence
    ])
    events = detect_whistles(audio, sr)
    assert len(events) >= 1
    assert abs(events[0]["timestamp"] - 2.0) < 0.5

def test_detect_horn():
    """A 400Hz loud tone should be detected as a horn"""
    sr = 22050
    audio = np.concatenate([
        make_silence(1.0, sr),
        make_sine_wave(400, 2.0, sr),   # horn is longer than whistle
        make_silence(1.0, sr),
    ])
    events = detect_horns(audio, sr)
    assert len(events) >= 1
    assert abs(events[0]["timestamp"] - 1.0) < 0.5

def test_detect_audio_events_combined():
    """Should detect both horn and whistles in sequence"""
    sr = 22050
    audio = np.concatenate([
        make_sine_wave(400, 2.0, sr),    # 0-2s horn (period start)
        make_silence(5.0, sr),           # 2-7s silence
        make_sine_wave(3000, 0.5, sr),   # 7-7.5s whistle (stoppage)
        make_silence(3.0, sr),           # 7.5-10.5s silence
    ])
    events = detect_audio_events(audio, sr)
    types = [e["type"] for e in events]
    assert "horn" in types
    assert "whistle" in types
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_audio_detection.py -v
```
Expected: FAIL

- [ ] **Step 3: Implement audio extraction and detection**

```python
# src/extraction/audio.py
import subprocess
import numpy as np
from pathlib import Path

def extract_audio(video_path: str | Path, output_path: str | Path, sample_rate: int = 22050) -> Path:
    """Extract audio track from video file using ffmpeg"""
    output_path = Path(output_path)
    cmd = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-vn", "-acodec", "pcm_s16le",
        "-ar", str(sample_rate), "-ac", "1",
        str(output_path)
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return output_path

def load_audio(path: str | Path, sample_rate: int = 22050) -> tuple[np.ndarray, int]:
    """Load a WAV file as numpy array"""
    import scipy.io.wavfile as wav
    sr, data = wav.read(str(path))
    if data.dtype == np.int16:
        data = data.astype(np.float32) / 32768.0
    return data, sr

def detect_whistles(audio: np.ndarray, sr: int,
                    min_freq: int = 2000, max_freq: int = 5000,
                    energy_threshold: float = 0.3,
                    window_seconds: float = 0.25) -> list[dict]:
    """Detect whistle sounds by finding high-energy segments in the whistle frequency band"""
    from scipy.signal import butter, sosfilt

    # Bandpass filter for whistle frequencies
    sos = butter(4, [min_freq, max_freq], btype='band', fs=sr, output='sos')
    filtered = sosfilt(sos, audio)

    # Compute energy in sliding windows
    window_size = int(sr * window_seconds)
    hop_size = window_size // 2
    events = []
    i = 0
    in_event = False
    event_start = 0

    while i + window_size <= len(filtered):
        energy = np.sqrt(np.mean(filtered[i:i+window_size] ** 2))
        if energy > energy_threshold and not in_event:
            in_event = True
            event_start = i
        elif energy <= energy_threshold and in_event:
            in_event = False
            timestamp = event_start / sr
            duration = (i - event_start) / sr
            if duration < 2.0:  # whistles are short, horns are long
                events.append({"type": "whistle", "timestamp": timestamp, "duration": duration})
        i += hop_size

    return events

def detect_horns(audio: np.ndarray, sr: int,
                 min_freq: int = 200, max_freq: int = 800,
                 energy_threshold: float = 0.3,
                 window_seconds: float = 0.5) -> list[dict]:
    """Detect horn/buzzer sounds — lower frequency, longer duration than whistles"""
    from scipy.signal import butter, sosfilt

    sos = butter(4, [min_freq, max_freq], btype='band', fs=sr, output='sos')
    filtered = sosfilt(sos, audio)

    window_size = int(sr * window_seconds)
    hop_size = window_size // 2
    events = []
    i = 0
    in_event = False
    event_start = 0

    while i + window_size <= len(filtered):
        energy = np.sqrt(np.mean(filtered[i:i+window_size] ** 2))
        if energy > energy_threshold and not in_event:
            in_event = True
            event_start = i
        elif energy <= energy_threshold and in_event:
            in_event = False
            timestamp = event_start / sr
            duration = (i - event_start) / sr
            if duration >= 1.0:  # horns are sustained
                events.append({"type": "horn", "timestamp": timestamp, "duration": duration})
        i += hop_size

    return events

def detect_audio_events(audio: np.ndarray, sr: int) -> list[dict]:
    """Detect all audio events and return sorted by timestamp"""
    whistles = detect_whistles(audio, sr)
    horns = detect_horns(audio, sr)
    all_events = whistles + horns
    all_events.sort(key=lambda e: e["timestamp"])
    return all_events
```

- [ ] **Step 4: Run tests and verify pass**

```bash
pytest tests/test_audio_detection.py -v
```
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add src/extraction/ tests/test_audio_detection.py
git commit -m "feat: audio event detection — whistle and horn/buzzer"
```

---

### Task 4: Smart Frame Extraction

**Files:**
- Create: `src/extraction/video.py`
- Test: `tests/test_frame_extraction.py`

- [ ] **Step 1: Write test for frame sampling logic**

```python
# tests/test_frame_extraction.py
import pytest
from src.extraction.video import compute_sample_plan

def test_background_sampling():
    """With no audio events, should sample at background FPS"""
    plan = compute_sample_plan(
        duration_seconds=60,
        audio_events=[],
        background_fps=0.5,
        event_fps=5,
        event_window=10
    )
    # 60 seconds * 0.5 FPS = 30 frames
    assert len(plan) == 30

def test_event_window_sampling():
    """Around an audio event, should sample at higher FPS"""
    plan = compute_sample_plan(
        duration_seconds=60,
        audio_events=[{"type": "whistle", "timestamp": 30.0}],
        background_fps=0.5,
        event_fps=5,
        event_window=10
    )
    # Frames around t=30 (20-40s) should be denser
    event_frames = [t for t in plan if 20 <= t <= 40]
    background_frames = [t for t in plan if t < 20 or t > 40]
    assert len(event_frames) > len(background_frames)

def test_no_duplicate_timestamps():
    """Sample plan should not have duplicate timestamps"""
    plan = compute_sample_plan(
        duration_seconds=60,
        audio_events=[
            {"type": "whistle", "timestamp": 25.0},
            {"type": "whistle", "timestamp": 30.0},
        ],
        background_fps=0.5,
        event_fps=5,
        event_window=10
    )
    assert len(plan) == len(set(plan))
```

- [ ] **Step 2: Run tests to verify fail**

```bash
pytest tests/test_frame_extraction.py -v
```

- [ ] **Step 3: Implement smart frame sampler**

```python
# src/extraction/video.py
import subprocess
from pathlib import Path

def compute_sample_plan(
    duration_seconds: float,
    audio_events: list[dict],
    background_fps: float = 0.5,
    event_fps: int = 5,
    event_window: int = 10
) -> list[float]:
    """Compute which timestamps to extract frames at.

    - Background: sample at background_fps
    - Around audio events: sample at event_fps within ±event_window seconds
    """
    timestamps = set()

    # Background sampling
    t = 0.0
    interval = 1.0 / background_fps
    while t < duration_seconds:
        timestamps.add(round(t, 2))
        t += interval

    # Event-window dense sampling
    for event in audio_events:
        et = event["timestamp"]
        start = max(0, et - event_window)
        end = min(duration_seconds, et + event_window)
        t = start
        interval = 1.0 / event_fps
        while t <= end:
            timestamps.add(round(t, 2))
            t += interval

    return sorted(timestamps)

def get_video_duration(video_path: str | Path) -> float:
    """Get video duration in seconds using ffprobe"""
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video_path)
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(result.stdout.strip())

def extract_frames(video_path: str | Path, timestamps: list[float], output_dir: str | Path) -> list[Path]:
    """Extract specific frames from video at given timestamps"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    for ts in timestamps:
        out_path = output_dir / f"frame_{ts:08.2f}.jpg"
        cmd = [
            "ffmpeg", "-y",
            "-ss", f"{ts:.2f}",
            "-i", str(video_path),
            "-frames:v", "1",
            "-q:v", "2",
            str(out_path)
        ]
        subprocess.run(cmd, capture_output=True, check=True)
        paths.append(out_path)

    return paths
```

- [ ] **Step 4: Run tests and verify pass**

```bash
pytest tests/test_frame_extraction.py -v
```

- [ ] **Step 5: Commit**

```bash
git add src/extraction/video.py tests/test_frame_extraction.py
git commit -m "feat: smart frame sampler — adaptive FPS based on audio events"
```

---

## Chunk 2: Gemini Analysis Layer

### Task 5: Gemini API Client

**Files:**
- Create: `src/analysis/__init__.py`
- Create: `src/analysis/gemini_client.py`
- Test: `tests/test_gemini_client.py`

- [ ] **Step 1: Write test for Gemini client (mocked)**

```python
# tests/test_gemini_client.py
import pytest
import json
from unittest.mock import AsyncMock, patch, MagicMock
from src.analysis.gemini_client import GeminiClient

@pytest.fixture
def client():
    return GeminiClient(api_key="test-key", model="gemini-3-flash")

@pytest.mark.asyncio
async def test_analyze_frames_returns_structured_json(client):
    """Gemini client should parse response into structured dict"""
    mock_response = MagicMock()
    mock_response.text = json.dumps({
        "events": [{"type": "faceoff", "timestamp": "02:30.0", "location": "center"}],
        "players_visible": [{"team": "home", "features": {"helmet_color": "black"}}],
        "zone": "home_attack"
    })

    with patch.object(client, '_call_gemini', new_callable=AsyncMock, return_value=mock_response):
        result = await client.analyze_frames(
            frame_paths=["/tmp/frame_00030.00.jpg"],
            context="Period 1, around timestamp 00:30"
        )
        assert "events" in result
        assert result["events"][0]["type"] == "faceoff"

@pytest.mark.asyncio
async def test_analyze_frames_handles_malformed_response(client):
    """Should handle cases where Gemini returns non-JSON"""
    mock_response = MagicMock()
    mock_response.text = "I see a hockey game being played"

    with patch.object(client, '_call_gemini', new_callable=AsyncMock, return_value=mock_response):
        result = await client.analyze_frames(
            frame_paths=["/tmp/frame_00030.00.jpg"],
            context="Period 1"
        )
        assert result is None or "error" in result
```

- [ ] **Step 2: Run tests to verify fail**

```bash
pytest tests/test_gemini_client.py -v
```

- [ ] **Step 3: Implement Gemini client**

```python
# src/analysis/gemini_client.py
import json
import asyncio
from pathlib import Path
from google import genai

class GeminiClient:
    ANALYSIS_PROMPT = """You are a professional ice hockey video analyst. Analyze these frames from a single-camera full-rink game recording.

For each set of frames, output ONLY a JSON object with:

1. "events": list of detected events. Each event:
   - "type": one of "faceoff", "stoppage", "shot", "save"
   - "timestamp": estimated time in "MM:SS.s" format
   - "location": for faceoff — "center", "home_left_circle", "home_right_circle", "away_left_circle", "away_right_circle"
   - "team": "home" or "away" if identifiable, null otherwise

2. "players_visible": list of players visible in frames. Each player:
   - "team": "home" or "away" (by jersey color)
   - "features": object with any visible features:
     - "jersey_number": {"value": int, "confidence": 0-1} if readable
     - "helmet_color", "gloves_color", "pants_color", "shin_guard_color", "stick_color": string if visible
     - "body_type": "tall_slim", "short_stocky", "medium", etc.

3. "zone": current zone of play — "home_attack", "away_attack", "neutral"

4. "player_count": {"home": int, "away": int} — count of skaters on ice (excluding goalies)

Context: {context}

Output ONLY valid JSON, no explanation."""

    def __init__(self, api_key: str, model: str = "gemini-3-flash"):
        self.client = genai.Client(api_key=api_key)
        self.model = model

    async def _call_gemini(self, contents: list):
        """Call Gemini API — separated for testability"""
        response = await asyncio.to_thread(
            self.client.models.generate_content,
            model=self.model,
            contents=contents
        )
        return response

    async def analyze_frames(self, frame_paths: list[str | Path], context: str = "") -> dict | None:
        """Send frames to Gemini for analysis, return parsed JSON"""
        contents = []
        for path in frame_paths:
            contents.append(genai.types.Part.from_image(str(path)))
        contents.append(self.ANALYSIS_PROMPT.format(context=context))

        response = await self._call_gemini(contents)

        try:
            text = response.text.strip()
            if text.startswith("```"):
                text = text.split("\n", 1)[1].rsplit("```", 1)[0]
            return json.loads(text)
        except (json.JSONDecodeError, AttributeError):
            return {"error": "Failed to parse response", "raw": response.text if response else ""}
```

- [ ] **Step 4: Run tests and verify pass**

```bash
pytest tests/test_gemini_client.py -v
```

- [ ] **Step 5: Commit**

```bash
git add src/analysis/__init__.py src/analysis/gemini_client.py tests/test_gemini_client.py
git commit -m "feat: Gemini API client with structured analysis prompt"
```

---

### Task 6: Event Detection State Machine

**Files:**
- Create: `src/analysis/event_detector.py`
- Test: `tests/test_event_detector.py`

- [ ] **Step 1: Write tests for event state machine**

```python
# tests/test_event_detector.py
import pytest
from src.analysis.event_detector import EventDetector

@pytest.fixture
def detector():
    return EventDetector()

def test_horn_then_center_faceoff_is_period_start(detector):
    """Horn + center faceoff → period_start"""
    detector.process_audio_event({"type": "horn", "timestamp": 0.0})
    events = detector.process_vision_result({
        "events": [{"type": "faceoff", "timestamp": "00:05.0", "location": "center"}],
        "player_count": {"home": 5, "away": 5},
        "zone": "neutral"
    }, base_timestamp=0.0)
    types = [e.type for e in events]
    assert "period_start" in types

def test_center_faceoff_after_play_is_goal(detector):
    """During active play, a center faceoff implies a goal was scored"""
    detector.state = "playing"  # simulate active play
    detector.current_period = 1
    events = detector.process_vision_result({
        "events": [{"type": "faceoff", "timestamp": "12:35.0", "location": "center"}],
        "player_count": {"home": 5, "away": 5},
        "zone": "neutral"
    }, base_timestamp=750.0)
    types = [e.type for e in events]
    assert "goal" in types

def test_player_count_drop_is_penalty(detector):
    """5v5 → 5v4 = penalty"""
    detector.state = "playing"
    detector.current_period = 1
    detector.last_player_count = {"home": 5, "away": 5}
    events = detector.process_vision_result({
        "events": [],
        "player_count": {"home": 5, "away": 4},
        "zone": "home_attack"
    }, base_timestamp=300.0)
    types = [e.type for e in events]
    assert "penalty_start" in types

def test_player_count_restore_is_penalty_end(detector):
    """5v4 → 5v5 = penalty end"""
    detector.state = "playing"
    detector.current_period = 1
    detector.last_player_count = {"home": 5, "away": 4}
    events = detector.process_vision_result({
        "events": [],
        "player_count": {"home": 5, "away": 5},
        "zone": "neutral"
    }, base_timestamp=420.0)
    types = [e.type for e in events]
    assert "penalty_end" in types

def test_horn_then_no_activity_is_period_end(detector):
    """Horn + 60s no faceoff → period_end"""
    detector.state = "playing"
    detector.current_period = 1
    detector.process_audio_event({"type": "horn", "timestamp": 900.0})
    # Simulate 60 seconds passing with no faceoff
    events = detector.check_period_end(current_timestamp=965.0)
    types = [e.type for e in events]
    assert "period_end" in types
```

- [ ] **Step 2: Run tests to verify fail**

```bash
pytest tests/test_event_detector.py -v
```

- [ ] **Step 3: Implement event detector state machine**

```python
# src/analysis/event_detector.py
from src.schemas.models import Event, FaceoffDetails, GoalDetails, PenaltyStartDetails, PenaltyEndDetails

class EventDetector:
    """State machine that converts raw audio + vision signals into typed game events.

    States: idle → playing → stopped → playing ...
    """

    def __init__(self):
        self.state = "idle"           # idle, playing, stopped
        self.current_period = 0
        self.last_player_count = {"home": 5, "away": 5}
        self.score = {"home": 0, "away": 0}
        self.pending_horn_timestamp = None
        self.last_faceoff_timestamp = None

    def process_audio_event(self, audio_event: dict):
        """Register an audio event for later correlation with vision"""
        if audio_event["type"] == "horn":
            self.pending_horn_timestamp = audio_event["timestamp"]

    def process_vision_result(self, vision: dict, base_timestamp: float) -> list[Event]:
        """Process a Gemini vision analysis result and emit typed events"""
        events = []

        player_count = vision.get("player_count", {})
        vision_events = vision.get("events", [])

        for ve in vision_events:
            if ve.get("type") == "faceoff":
                location = ve.get("location", "")
                faceoff_ts = ve.get("timestamp", f"{base_timestamp/60:02.0f}:{base_timestamp%60:04.1f}")

                # Center faceoff logic
                if location == "center":
                    if self.state == "idle" and self.pending_horn_timestamp is not None:
                        # Horn + center faceoff = period start
                        self.current_period += 1
                        self.state = "playing"
                        self.pending_horn_timestamp = None
                        events.append(Event(
                            type="period_start",
                            timestamp=faceoff_ts,
                            period=self.current_period
                        ))
                    elif self.state == "playing":
                        # Center faceoff during play = goal scored
                        self.score["home"] += 1  # TODO: determine which team
                        events.append(Event(
                            type="goal",
                            timestamp=faceoff_ts,
                            period=self.current_period,
                            details=GoalDetails(score_after=dict(self.score))
                        ))

                # All faceoffs are recorded
                events.append(Event(
                    type="faceoff",
                    timestamp=faceoff_ts,
                    period=self.current_period,
                    details=FaceoffDetails(location=location)
                ))
                self.last_faceoff_timestamp = base_timestamp
                self.state = "playing"

            elif ve.get("type") in ("shot", "save"):
                events.append(Event(
                    type=ve["type"],
                    timestamp=ve.get("timestamp", ""),
                    period=self.current_period,
                    confidence=ve.get("confidence", 0.5)
                ))

        # Player count change detection
        if player_count:
            prev_home = self.last_player_count.get("home", 5)
            prev_away = self.last_player_count.get("away", 5)
            curr_home = player_count.get("home", 5)
            curr_away = player_count.get("away", 5)

            ts_str = f"{base_timestamp/60:02.0f}:{base_timestamp%60:04.1f}"

            if prev_home == prev_away and curr_home != curr_away:
                # Penalty started
                situation = f"{max(curr_home, curr_away)}v{min(curr_home, curr_away)}"
                penalized_team = "away" if curr_away < curr_home else "home"
                events.append(Event(
                    type="penalty_start",
                    timestamp=ts_str,
                    period=self.current_period,
                    team=penalized_team,
                    details=PenaltyStartDetails(situation=situation)
                ))
            elif prev_home != prev_away and curr_home == curr_away:
                # Penalty ended
                situation = f"{curr_home}v{curr_away}"
                events.append(Event(
                    type="penalty_end",
                    timestamp=ts_str,
                    period=self.current_period,
                    details=PenaltyEndDetails(situation=situation)
                ))

            self.last_player_count = dict(player_count)

        return events

    def check_period_end(self, current_timestamp: float) -> list[Event]:
        """Check if a pending horn has gone long enough without a faceoff to be a period end"""
        events = []
        if self.pending_horn_timestamp is not None:
            elapsed = current_timestamp - self.pending_horn_timestamp
            if elapsed >= 60:
                ts_str = f"{self.pending_horn_timestamp/60:02.0f}:{self.pending_horn_timestamp%60:04.1f}"
                events.append(Event(
                    type="period_end",
                    timestamp=ts_str,
                    period=self.current_period
                ))
                self.state = "idle"
                self.pending_horn_timestamp = None
        return events
```

- [ ] **Step 4: Run tests and verify pass**

```bash
pytest tests/test_event_detector.py -v
```

- [ ] **Step 5: Commit**

```bash
git add src/analysis/event_detector.py tests/test_event_detector.py
git commit -m "feat: event detection state machine — horn/faceoff/penalty logic"
```

---

### Task 7: Player Registry

**Files:**
- Create: `src/analysis/player_registry.py`
- Test: `tests/test_player_registry.py`

- [ ] **Step 1: Write tests for player accumulative profiling**

```python
# tests/test_player_registry.py
import pytest
from src.analysis.player_registry import PlayerRegistry

@pytest.fixture
def registry():
    return PlayerRegistry()

def test_new_player_registered(registry):
    """First sighting of unique features creates a new player"""
    registry.update("home", {
        "helmet_color": "black",
        "gloves_color": "red",
        "body_type": "tall_slim"
    }, timestamp="00:32.0", period=1)
    assert len(registry.get_players("home")) == 1

def test_same_features_match_existing(registry):
    """Same feature combo should match existing player, not create new"""
    registry.update("home", {
        "helmet_color": "black",
        "gloves_color": "red",
        "body_type": "tall_slim"
    }, timestamp="00:32.0", period=1)
    registry.update("home", {
        "helmet_color": "black",
        "gloves_color": "red",
        "body_type": "tall_slim"
    }, timestamp="01:45.0", period=1)
    assert len(registry.get_players("home")) == 1

def test_jersey_number_backfill(registry):
    """When jersey number is confirmed, it should update the player record"""
    registry.update("home", {
        "helmet_color": "black",
        "gloves_color": "red"
    }, timestamp="00:32.0", period=1)
    registry.update("home", {
        "helmet_color": "black",
        "gloves_color": "red",
        "jersey_number": {"value": 17, "confidence": 0.9}
    }, timestamp="05:00.0", period=1)
    players = registry.get_players("home")
    assert len(players) == 1
    assert players[0].features.jersey_number["value"] == 17

def test_different_features_create_separate_players(registry):
    """Different feature combos should be separate players"""
    registry.update("home", {"gloves_color": "red", "body_type": "tall_slim"}, timestamp="00:32.0", period=1)
    registry.update("home", {"gloves_color": "white", "body_type": "short_stocky"}, timestamp="00:32.0", period=1)
    assert len(registry.get_players("home")) == 2

def test_jersey_number_is_primary_key(registry):
    """Two sightings with same jersey number should merge even if other features differ slightly"""
    registry.update("home", {
        "jersey_number": {"value": 17, "confidence": 0.8},
        "gloves_color": "red"
    }, timestamp="01:00.0", period=1)
    registry.update("home", {
        "jersey_number": {"value": 17, "confidence": 0.9},
        "gloves_color": "red",
        "helmet_color": "black"
    }, timestamp="05:00.0", period=1)
    players = registry.get_players("home")
    assert len(players) == 1
    assert players[0].features.helmet_color == "black"  # backfilled

def test_sightings_recorded(registry):
    """Each update should record a sighting"""
    registry.update("home", {"gloves_color": "red"}, timestamp="00:32.0", period=1)
    registry.update("home", {"gloves_color": "red"}, timestamp="01:00.0", period=1)
    sightings = registry.get_sightings()
    assert len(sightings) == 2
```

- [ ] **Step 2: Run tests to verify fail**

```bash
pytest tests/test_player_registry.py -v
```

- [ ] **Step 3: Implement player registry**

```python
# src/analysis/player_registry.py
from src.schemas.models import Player, PlayerFeatures, Sighting

class PlayerRegistry:
    """Accumulative player identification system.

    Matches new sightings to existing player profiles using available features.
    Priority: jersey_number (if high confidence) > feature combination similarity.
    Features only accumulate — never overwritten with lower-confidence data.
    """

    def __init__(self, match_threshold: float = 0.5):
        self.players: dict[str, list[Player]] = {"home": [], "away": []}
        self.sightings: list[Sighting] = []
        self.match_threshold = match_threshold
        self._next_id: dict[str, int] = {"home": 1, "away": 1}

    def update(self, team: str, features_dict: dict, timestamp: str, period: int) -> str:
        """Process a player sighting. Returns player_id."""
        jersey = features_dict.get("jersey_number")
        matched_player = None
        match_method = ""

        # Try jersey number match first
        if jersey and jersey.get("value") is not None and jersey.get("confidence", 0) >= 0.7:
            for p in self.players[team]:
                if (p.features.jersey_number
                        and p.features.jersey_number.get("value") == jersey["value"]):
                    matched_player = p
                    match_method = "jersey_number"
                    break

        # Try feature similarity match
        if matched_player is None:
            best_score = 0
            best_player = None
            comparable_keys = ["helmet_color", "gloves_color", "pants_color",
                             "shin_guard_color", "stick_color", "body_type"]

            for p in self.players[team]:
                score = 0
                total = 0
                for key in comparable_keys:
                    new_val = features_dict.get(key)
                    existing_val = getattr(p.features, key, None)
                    if new_val is not None and existing_val is not None:
                        total += 1
                        if new_val == existing_val:
                            score += 1
                if total > 0 and score / total >= self.match_threshold and score > best_score:
                    best_score = score
                    best_player = p
                    match_method = "+".join(
                        k for k in comparable_keys
                        if features_dict.get(k) and getattr(p.features, k, None) == features_dict.get(k)
                    )

            if best_player is not None:
                matched_player = best_player

        # Create new player if no match
        if matched_player is None:
            pid = f"{team}_p{self._next_id[team]}"
            self._next_id[team] += 1
            new_features = PlayerFeatures(**{
                k: v for k, v in features_dict.items()
                if k in PlayerFeatures.model_fields
            })
            matched_player = Player(
                player_id=pid,
                team=team,
                features=new_features,
                first_seen=timestamp,
                confirmed=jersey is not None and jersey.get("confidence", 0) >= 0.9
            )
            self.players[team].append(matched_player)
            match_method = "new"
        else:
            # Accumulate features — only fill in missing or upgrade confidence
            for key in ["helmet_color", "gloves_color", "pants_color",
                       "shin_guard_color", "stick_color", "body_type", "skating_style"]:
                new_val = features_dict.get(key)
                if new_val is not None and getattr(matched_player.features, key) is None:
                    setattr(matched_player.features, key, new_val)

            # Update jersey number if higher confidence
            new_jersey = features_dict.get("jersey_number")
            if new_jersey and new_jersey.get("value") is not None:
                existing = matched_player.features.jersey_number
                if existing is None or new_jersey.get("confidence", 0) > existing.get("confidence", 0):
                    matched_player.features.jersey_number = new_jersey
                    if new_jersey.get("confidence", 0) >= 0.9:
                        matched_player.confirmed = True

        # Record sighting
        self.sightings.append(Sighting(
            timestamp=timestamp,
            period=period,
            player_id=matched_player.player_id,
            match_method=match_method,
            confidence=self._compute_confidence(matched_player, features_dict)
        ))

        return matched_player.player_id

    def _compute_confidence(self, player: Player, features_dict: dict) -> float:
        """Compute match confidence based on how many features matched"""
        jersey = features_dict.get("jersey_number")
        if jersey and jersey.get("confidence", 0) >= 0.9:
            return 0.95

        comparable_keys = ["helmet_color", "gloves_color", "pants_color",
                         "shin_guard_color", "stick_color", "body_type"]
        matched = 0
        total = 0
        for key in comparable_keys:
            new_val = features_dict.get(key)
            existing_val = getattr(player.features, key, None)
            if new_val is not None and existing_val is not None:
                total += 1
                if new_val == existing_val:
                    matched += 1
        return matched / total if total > 0 else 0.3

    def get_players(self, team: str) -> list[Player]:
        return self.players[team]

    def get_sightings(self) -> list[Sighting]:
        return self.sightings
```

- [ ] **Step 4: Run tests and verify pass**

```bash
pytest tests/test_player_registry.py -v
```

- [ ] **Step 5: Commit**

```bash
git add src/analysis/player_registry.py tests/test_player_registry.py
git commit -m "feat: player registry with accumulative feature profiling"
```

---

### Task 8: Zone Tracker

**Files:**
- Create: `src/analysis/zone_tracker.py`
- Test: `tests/test_zone_tracker.py`

- [ ] **Step 1: Write test for zone time tracking**

```python
# tests/test_zone_tracker.py
import pytest
from src.analysis.zone_tracker import ZoneTracker

@pytest.fixture
def tracker():
    return ZoneTracker(interval_seconds=300)  # 5 min intervals

def test_zone_accumulation(tracker):
    """Zone observations should accumulate into interval stats"""
    # Simulate 10 observations in first 5 minutes
    for i in range(10):
        tracker.record(timestamp=i * 30.0, period=1, zone="home_attack")

    stats = tracker.get_stats()
    assert len(stats) >= 1
    assert stats[0].home_attack_pct > 0.5

def test_mixed_zones(tracker):
    """Mixed zone observations should split percentage"""
    # 6 home_attack, 4 away_attack
    for i in range(6):
        tracker.record(timestamp=i * 10.0, period=1, zone="home_attack")
    for i in range(4):
        tracker.record(timestamp=60 + i * 10.0, period=1, zone="away_attack")

    stats = tracker.get_stats()
    assert stats[0].home_attack_pct == pytest.approx(0.6)
    assert stats[0].away_attack_pct == pytest.approx(0.4)

def test_neutral_zone_splits_evenly(tracker):
    """Neutral zone should count as 50/50"""
    for i in range(10):
        tracker.record(timestamp=i * 10.0, period=1, zone="neutral")

    stats = tracker.get_stats()
    assert stats[0].home_attack_pct == pytest.approx(0.5)
```

- [ ] **Step 2: Run tests to verify fail**

```bash
pytest tests/test_zone_tracker.py -v
```

- [ ] **Step 3: Implement zone tracker**

```python
# src/analysis/zone_tracker.py
from src.schemas.models import ZoneStat

class ZoneTracker:
    """Tracks which zone the play is in over time, outputs interval statistics."""

    def __init__(self, interval_seconds: int = 300):
        self.interval_seconds = interval_seconds
        self.observations: list[dict] = []

    def record(self, timestamp: float, period: int, zone: str):
        self.observations.append({
            "timestamp": timestamp,
            "period": period,
            "zone": zone
        })

    def get_stats(self) -> list[ZoneStat]:
        if not self.observations:
            return []

        # Group by period and interval
        intervals: dict[tuple, list] = {}
        for obs in self.observations:
            period = obs["period"]
            interval_idx = int(obs["timestamp"] // self.interval_seconds)
            key = (period, interval_idx)
            intervals.setdefault(key, []).append(obs["zone"])

        stats = []
        for (period, idx), zones in sorted(intervals.items()):
            home_attack = 0
            away_attack = 0
            for z in zones:
                if z == "home_attack":
                    home_attack += 1
                elif z == "away_attack":
                    away_attack += 1
                else:  # neutral
                    home_attack += 0.5
                    away_attack += 0.5

            total = home_attack + away_attack
            start_sec = idx * self.interval_seconds
            end_sec = start_sec + self.interval_seconds

            stats.append(ZoneStat(
                period=period,
                interval_start=f"{int(start_sec//60):02d}:{int(start_sec%60):02d}",
                interval_end=f"{int(end_sec//60):02d}:{int(end_sec%60):02d}",
                home_attack_pct=round(home_attack / total, 2) if total > 0 else 0.5,
                away_attack_pct=round(away_attack / total, 2) if total > 0 else 0.5,
            ))

        return stats
```

- [ ] **Step 4: Run tests and verify pass**

```bash
pytest tests/test_zone_tracker.py -v
```

- [ ] **Step 5: Commit**

```bash
git add src/analysis/zone_tracker.py tests/test_zone_tracker.py
git commit -m "feat: zone tracker — attack/defense time ratio by interval"
```

---

## Chunk 3: Pipeline Orchestration & Output

### Task 9: Main Pipeline Orchestrator

**Files:**
- Create: `src/pipeline.py`
- Test: `tests/test_pipeline.py`

- [ ] **Step 1: Write integration test for pipeline (mocked Gemini)**

```python
# tests/test_pipeline.py
import pytest
import json
from unittest.mock import AsyncMock, patch, MagicMock
from pathlib import Path
from src.pipeline import Pipeline
from src.config import Config

@pytest.fixture
def config(tmp_path):
    return Config(
        gemini_api_key="test-key",
        work_dir=tmp_path / "work",
        output_dir=tmp_path / "output"
    )

@pytest.mark.asyncio
async def test_pipeline_produces_game_output(config):
    """Full pipeline should produce a Game object with events"""
    # This is an integration test — we mock the external boundaries
    # (ffmpeg and Gemini) but let the internal logic run for real

    mock_gemini_response = {
        "events": [
            {"type": "faceoff", "timestamp": "00:05.0", "location": "center"}
        ],
        "players_visible": [
            {"team": "home", "features": {"helmet_color": "black", "gloves_color": "red"}}
        ],
        "player_count": {"home": 5, "away": 5},
        "zone": "home_attack"
    }

    with patch("src.pipeline.extract_audio") as mock_extract_audio, \
         patch("src.pipeline.load_audio") as mock_load_audio, \
         patch("src.pipeline.detect_audio_events") as mock_detect, \
         patch("src.pipeline.get_video_duration", return_value=60.0), \
         patch("src.pipeline.extract_frames", return_value=[Path("/tmp/frame.jpg")]):

        mock_load_audio.return_value = (MagicMock(), 22050)
        mock_detect.return_value = [
            {"type": "horn", "timestamp": 0.0, "duration": 2.0}
        ]

        pipeline = Pipeline(config)
        pipeline.gemini = AsyncMock()
        pipeline.gemini.analyze_frames = AsyncMock(return_value=mock_gemini_response)

        game = await pipeline.run("/fake/video.mp4", home_name="Eagles", away_name="Bears",
                                   home_color="blue", away_color="white")

        assert len(game.events) > 0
        assert game.game.teams["home"].name == "Eagles"
```

- [ ] **Step 2: Run test to verify fail**

```bash
pytest tests/test_pipeline.py -v
```

- [ ] **Step 3: Implement pipeline orchestrator**

```python
# src/pipeline.py
import asyncio
from pathlib import Path
from src.config import Config
from src.extraction.audio import extract_audio, load_audio, detect_audio_events
from src.extraction.video import compute_sample_plan, get_video_duration, extract_frames
from src.analysis.gemini_client import GeminiClient
from src.analysis.event_detector import EventDetector
from src.analysis.player_registry import PlayerRegistry
from src.analysis.zone_tracker import ZoneTracker
from src.schemas.models import Game, GameMeta, Team

class Pipeline:
    def __init__(self, config: Config):
        self.config = config
        self.gemini = GeminiClient(api_key=config.gemini_api_key, model=config.gemini_model)
        self.event_detector = EventDetector()
        self.player_registry = PlayerRegistry()
        self.zone_tracker = ZoneTracker()

    async def run(self, video_path: str, home_name: str, away_name: str,
                  home_color: str, away_color: str) -> Game:
        video_path = Path(video_path)
        work_dir = self.config.work_dir
        work_dir.mkdir(parents=True, exist_ok=True)

        # Step 1: Extract and analyze audio
        audio_path = work_dir / "audio.wav"
        extract_audio(video_path, audio_path)
        audio_data, sr = load_audio(audio_path)
        audio_events = detect_audio_events(audio_data, sr)

        # Step 2: Compute smart frame sample plan
        duration = get_video_duration(video_path)
        sample_plan = compute_sample_plan(
            duration_seconds=duration,
            audio_events=audio_events,
            background_fps=self.config.background_fps,
            event_fps=self.config.event_fps,
            event_window=self.config.event_window_seconds
        )

        # Step 3: Extract frames
        frames_dir = work_dir / "frames"
        frame_paths = extract_frames(video_path, sample_plan, frames_dir)

        # Step 4: Feed audio events to detector
        for ae in audio_events:
            self.event_detector.process_audio_event(ae)

        # Step 5: Batch frames and send to Gemini
        all_events = []
        batch_size = 20  # frames per Gemini call
        for i in range(0, len(frame_paths), batch_size):
            batch = frame_paths[i:i + batch_size]
            base_ts = sample_plan[i]
            end_ts = sample_plan[min(i + batch_size - 1, len(sample_plan) - 1)]
            context = f"Timestamps {base_ts:.1f}s - {end_ts:.1f}s. Home team: {home_color} jerseys. Away team: {away_color} jerseys."

            result = await self.gemini.analyze_frames(batch, context=context)
            if result and "error" not in result:
                # Process events
                events = self.event_detector.process_vision_result(result, base_timestamp=base_ts)
                all_events.extend(events)

                # Process players
                for pv in result.get("players_visible", []):
                    self.player_registry.update(
                        team=pv["team"],
                        features_dict=pv.get("features", {}),
                        timestamp=f"{base_ts/60:02.0f}:{base_ts%60:04.1f}",
                        period=self.event_detector.current_period or 1
                    )

                # Process zone
                zone = result.get("zone")
                if zone:
                    self.zone_tracker.record(
                        timestamp=base_ts,
                        period=self.event_detector.current_period or 1,
                        zone=zone
                    )

            # Check for period end after each batch
            period_events = self.event_detector.check_period_end(end_ts)
            all_events.extend(period_events)

        # Step 6: Assemble output
        game = Game(
            game=GameMeta(
                date="",  # to be set by caller
                teams={
                    "home": Team(name=home_name, jersey_color=home_color),
                    "away": Team(name=away_name, jersey_color=away_color),
                }
            ),
            players={
                "home": self.player_registry.get_players("home"),
                "away": self.player_registry.get_players("away"),
            },
            events=all_events,
            zone_stats=self.zone_tracker.get_stats(),
            sightings=self.player_registry.get_sightings(),
        )

        return game
```

- [ ] **Step 4: Run test and verify pass**

```bash
pytest tests/test_pipeline.py -v
```

- [ ] **Step 5: Commit**

```bash
git add src/pipeline.py tests/test_pipeline.py
git commit -m "feat: main pipeline orchestrator — audio→frames→gemini→events"
```

---

### Task 10: Highlight Clipper

**Files:**
- Create: `src/output/__init__.py`
- Create: `src/output/highlight_clipper.py`
- Test: `tests/test_highlight_clipper.py`

- [ ] **Step 1: Write test for clip generation logic**

```python
# tests/test_highlight_clipper.py
import pytest
from src.output.highlight_clipper import compute_clips
from src.schemas.models import Event, GoalDetails, FaceoffDetails

def test_goal_generates_clip():
    """A goal event should produce a clip with pre-roll and post-roll"""
    events = [
        Event(type="goal", timestamp="12:33.0", period=1,
              details=GoalDetails(score_after={"home": 1, "away": 0}))
    ]
    clips = compute_clips(events)
    assert len(clips) == 1
    assert clips[0]["start_seconds"] == pytest.approx(12*60+33 - 10, abs=1)
    assert clips[0]["end_seconds"] == pytest.approx(12*60+33 + 5, abs=1)

def test_no_clips_for_routine_faceoff():
    """A non-center faceoff should not generate a clip"""
    events = [
        Event(type="faceoff", timestamp="05:00.0", period=1,
              details=FaceoffDetails(location="home_left_circle"))
    ]
    clips = compute_clips(events)
    assert len(clips) == 0

def test_overlapping_clips_merge():
    """Two events close together should produce one merged clip"""
    events = [
        Event(type="goal", timestamp="12:33.0", period=1,
              details=GoalDetails(score_after={"home": 1, "away": 0})),
        Event(type="goal", timestamp="12:40.0", period=1,
              details=GoalDetails(score_after={"home": 2, "away": 0})),
    ]
    clips = compute_clips(events)
    assert len(clips) == 1  # merged
```

- [ ] **Step 2: Run tests to verify fail**

```bash
pytest tests/test_highlight_clipper.py -v
```

- [ ] **Step 3: Implement highlight clipper**

```python
# src/output/highlight_clipper.py
import subprocess
from pathlib import Path
from src.schemas.models import Event

# Which event types generate highlight clips, and their pre/post roll in seconds
CLIP_RULES = {
    "goal":          {"pre": 10, "post": 5},
    "save":          {"pre": 5,  "post": 3},
    "penalty_start": {"pre": 5,  "post": 5},
}

def parse_timestamp_to_seconds(ts: str) -> float:
    """Convert MM:SS.s to total seconds"""
    parts = ts.split(":")
    if len(parts) == 2:
        minutes, seconds = parts
        return float(minutes) * 60 + float(seconds)
    return float(ts)

def compute_clips(events: list[Event], min_confidence: float = 0.0) -> list[dict]:
    """Compute clip time ranges from events"""
    raw_clips = []
    for event in events:
        rule = CLIP_RULES.get(event.type)
        if rule is None:
            continue
        if event.confidence < min_confidence:
            continue
        center = parse_timestamp_to_seconds(event.timestamp)
        raw_clips.append({
            "start_seconds": max(0, center - rule["pre"]),
            "end_seconds": center + rule["post"],
            "event_type": event.type,
            "period": event.period,
            "timestamp": event.timestamp,
        })

    if not raw_clips:
        return []

    # Merge overlapping clips
    raw_clips.sort(key=lambda c: c["start_seconds"])
    merged = [raw_clips[0]]
    for clip in raw_clips[1:]:
        if clip["start_seconds"] <= merged[-1]["end_seconds"]:
            merged[-1]["end_seconds"] = max(merged[-1]["end_seconds"], clip["end_seconds"])
            merged[-1]["event_type"] += "+" + clip["event_type"]
        else:
            merged.append(clip)

    return merged

def cut_clips(video_path: str | Path, clips: list[dict], output_dir: str | Path) -> list[Path]:
    """Use ffmpeg to cut clips from video"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    for i, clip in enumerate(clips):
        out_path = output_dir / f"highlight_{i:03d}_{clip['event_type']}.mp4"
        duration = clip["end_seconds"] - clip["start_seconds"]
        cmd = [
            "ffmpeg", "-y",
            "-ss", f"{clip['start_seconds']:.2f}",
            "-i", str(video_path),
            "-t", f"{duration:.2f}",
            "-c", "copy",
            str(out_path)
        ]
        subprocess.run(cmd, capture_output=True, check=True)
        paths.append(out_path)

    return paths

def concat_highlights(clip_paths: list[Path], output_path: str | Path) -> Path:
    """Concatenate clips into one highlight reel"""
    output_path = Path(output_path)
    list_file = output_path.parent / "concat_list.txt"
    list_file.write_text("\n".join(f"file '{p.resolve()}'" for p in clip_paths))

    cmd = [
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0",
        "-i", str(list_file),
        "-c", "copy",
        str(output_path)
    ]
    subprocess.run(cmd, capture_output=True, check=True)
    list_file.unlink()
    return output_path
```

- [ ] **Step 4: Run tests and verify pass**

```bash
pytest tests/test_highlight_clipper.py -v
```

- [ ] **Step 5: Commit**

```bash
git add src/output/ tests/test_highlight_clipper.py
git commit -m "feat: highlight clipper — auto-clip and merge by event timestamps"
```

---

### Task 11: Stats Report Generator

**Files:**
- Create: `src/output/stats_report.py`
- Test: `tests/test_stats_report.py`

- [ ] **Step 1: Write test for stats report**

```python
# tests/test_stats_report.py
import pytest
from src.output.stats_report import generate_report
from src.schemas.models import (
    Game, GameMeta, Team, Event, GoalDetails, PenaltyStartDetails,
    PenaltyEndDetails, ZoneStat, Player, PlayerFeatures
)

@pytest.fixture
def sample_game():
    return Game(
        game=GameMeta(
            date="2026-03-15",
            teams={
                "home": Team(name="Eagles", jersey_color="blue"),
                "away": Team(name="Bears", jersey_color="white"),
            }
        ),
        events=[
            Event(type="period_start", timestamp="00:05.0", period=1),
            Event(type="goal", timestamp="12:33.0", period=1, team="home",
                  details=GoalDetails(score_after={"home": 1, "away": 0})),
            Event(type="penalty_start", timestamp="15:20.0", period=1, team="away",
                  details=PenaltyStartDetails(situation="5v4")),
            Event(type="penalty_end", timestamp="17:20.0", period=1,
                  details=PenaltyEndDetails(situation="5v5")),
            Event(type="period_end", timestamp="25:00.0", period=1),
        ],
        zone_stats=[
            ZoneStat(period=1, interval_start="00:00", interval_end="05:00",
                     home_attack_pct=0.62, away_attack_pct=0.38),
        ],
        players={
            "home": [Player(player_id="home_p1", team="home",
                           features=PlayerFeatures(jersey_number={"value": 17, "confidence": 0.9}),
                           first_seen="00:32.0", confirmed=True)],
            "away": []
        },
        sightings=[]
    )

def test_report_contains_final_score(sample_game):
    report = generate_report(sample_game)
    assert "1 - 0" in report or "1-0" in report

def test_report_contains_team_names(sample_game):
    report = generate_report(sample_game)
    assert "Eagles" in report
    assert "Bears" in report

def test_report_contains_zone_stats(sample_game):
    report = generate_report(sample_game)
    assert "62" in report or "0.62" in report

def test_report_contains_penalties(sample_game):
    report = generate_report(sample_game)
    assert "penalty" in report.lower() or "犯规" in report.lower()
```

- [ ] **Step 2: Run tests to verify fail**

```bash
pytest tests/test_stats_report.py -v
```

- [ ] **Step 3: Implement stats report**

```python
# src/output/stats_report.py
import json
from pathlib import Path
from src.schemas.models import Game

def generate_report(game: Game) -> str:
    """Generate a text summary report of the game"""
    lines = []
    home = game.game.teams["home"]
    away = game.game.teams["away"]

    # Header
    lines.append(f"# Game Report: {home.name} vs {away.name}")
    lines.append(f"Date: {game.game.date}")
    lines.append("")

    # Final score
    final_score = {"home": 0, "away": 0}
    goals = [e for e in game.events if e.type == "goal"]
    for g in goals:
        if g.details and hasattr(g.details, 'score_after'):
            final_score = g.details.score_after
    lines.append(f"## Final Score: {home.name} {final_score.get('home', 0)} - {final_score.get('away', 0)} {away.name}")
    lines.append("")

    # Goals timeline
    if goals:
        lines.append("## Goals")
        for g in goals:
            team_name = home.name if g.team == "home" else away.name if g.team == "away" else "Unknown"
            lines.append(f"- P{g.period} {g.timestamp} — {team_name}")
        lines.append("")

    # Penalties
    penalties = [e for e in game.events if e.type == "penalty_start"]
    if penalties:
        lines.append("## Penalties")
        for p in penalties:
            team_name = home.name if p.team == "home" else away.name if p.team == "away" else "Unknown"
            situation = p.details.situation if p.details else ""
            lines.append(f"- P{p.period} {p.timestamp} — {team_name} ({situation})")
        lines.append("")

    # Zone stats
    if game.zone_stats:
        lines.append("## Zone Control")
        lines.append(f"| Period | Interval | {home.name} Attack % | {away.name} Attack % |")
        lines.append("|--------|----------|---------------------|---------------------|")
        for z in game.zone_stats:
            lines.append(f"| {z.period} | {z.interval_start}-{z.interval_end} | {z.home_attack_pct*100:.0f}% | {z.away_attack_pct*100:.0f}% |")
        lines.append("")

    # Player roster
    for team_key in ["home", "away"]:
        players = game.players.get(team_key, [])
        if players:
            team_name = home.name if team_key == "home" else away.name
            lines.append(f"## {team_name} Players Identified")
            for p in players:
                number = ""
                if p.features.jersey_number and p.features.jersey_number.get("value"):
                    number = f"#{p.features.jersey_number['value']} "
                status = "confirmed" if p.confirmed else "tentative"
                lines.append(f"- {number}{p.player_id} ({status})")
            lines.append("")

    # Shots and saves summary
    shots = len([e for e in game.events if e.type == "shot"])
    saves = len([e for e in game.events if e.type == "save"])
    if shots or saves:
        lines.append("## Shot Activity (approximate)")
        lines.append(f"- Shots detected: {shots}")
        lines.append(f"- Saves detected: {saves}")
        lines.append("")

    return "\n".join(lines)

def save_report(game: Game, output_path: str | Path):
    """Save report to file"""
    report = generate_report(game)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report, encoding="utf-8")
    return path

def save_json(game: Game, output_path: str | Path):
    """Save full game data as JSON"""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(game.model_dump_json(indent=2), encoding="utf-8")
    return path
```

- [ ] **Step 4: Run tests and verify pass**

```bash
pytest tests/test_stats_report.py -v
```

- [ ] **Step 5: Commit**

```bash
git add src/output/stats_report.py tests/test_stats_report.py
git commit -m "feat: stats report generator — game summary with scores, penalties, zones"
```

---

### Task 12: CLI Entry Point

**Files:**
- Create: `src/cli.py`

- [ ] **Step 1: Implement CLI**

```python
# src/cli.py
import argparse
import asyncio
from pathlib import Path
from src.config import Config
from src.pipeline import Pipeline
from src.output.highlight_clipper import compute_clips, cut_clips, concat_highlights
from src.output.stats_report import save_report, save_json

def main():
    parser = argparse.ArgumentParser(description="Ice Hockey Video Analysis")
    parser.add_argument("video", help="Path to game video file")
    parser.add_argument("--home-name", required=True, help="Home team name")
    parser.add_argument("--away-name", required=True, help="Away team name")
    parser.add_argument("--home-color", required=True, help="Home jersey color")
    parser.add_argument("--away-color", required=True, help="Away jersey color")
    parser.add_argument("--date", default="", help="Game date (YYYY-MM-DD)")
    parser.add_argument("--api-key", required=True, help="Gemini API key")
    parser.add_argument("--output-dir", default="./output", help="Output directory")
    parser.add_argument("--no-highlights", action="store_true", help="Skip highlight generation")

    args = parser.parse_args()

    config = Config(
        gemini_api_key=args.api_key,
        output_dir=Path(args.output_dir)
    )

    pipeline = Pipeline(config)

    game = asyncio.run(pipeline.run(
        video_path=args.video,
        home_name=args.home_name,
        away_name=args.away_name,
        home_color=args.home_color,
        away_color=args.away_color
    ))
    game.game.date = args.date

    # Save outputs
    output_dir = Path(args.output_dir)
    save_json(game, output_dir / "game_data.json")
    save_report(game, output_dir / "game_report.md")
    print(f"Game data saved to {output_dir / 'game_data.json'}")
    print(f"Report saved to {output_dir / 'game_report.md'}")

    # Highlights
    if not args.no_highlights:
        clips = compute_clips(game.events)
        if clips:
            clip_paths = cut_clips(args.video, clips, output_dir / "clips")
            highlight_path = concat_highlights(clip_paths, output_dir / "highlights.mp4")
            print(f"Highlights saved to {highlight_path}")
            print(f"Individual clips: {len(clip_paths)}")
        else:
            print("No highlight-worthy events detected")

if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Verify it runs with --help**

```bash
python -m src.cli --help
```

- [ ] **Step 3: Commit**

```bash
git add src/cli.py
git commit -m "feat: CLI entry point for end-to-end game analysis"
```

---

## Execution Order & Dependencies

```
Task 1: Project Setup          ← no dependency
Task 2: Schemas                ← depends on Task 1
Task 3: Audio Detection        ← depends on Task 1
Task 4: Frame Extraction       ← depends on Task 1
Task 5: Gemini Client          ← depends on Task 2
Task 6: Event Detector         ← depends on Task 2
Task 7: Player Registry        ← depends on Task 2
Task 8: Zone Tracker           ← depends on Task 2
Task 9: Pipeline               ← depends on Tasks 3-8
Task 10: Highlight Clipper     ← depends on Task 2
Task 11: Stats Report          ← depends on Task 2
Task 12: CLI                   ← depends on Tasks 9-11
```

Tasks 3, 4 can run in parallel. Tasks 5, 6, 7, 8, 10, 11 can run in parallel (all only depend on Task 2).

---

## Post-MVP Iteration Ideas

These are **not** in scope for this plan, but noted for future reference:

1. **Real video calibration** — Run on an actual game video and tune audio detection thresholds (whistle/horn frequency bands, energy threshold)
2. **Gemini prompt tuning** — Iterate on the analysis prompt based on actual Gemini responses
3. **Async streaming pipeline** — Process video in chunks as they're cut (the "方案C" from our discussion)
4. **Local pre-filter** — Use ffmpeg scene detection + optical flow to further reduce frames sent to Gemini
5. **Player name mapping** — Let user provide a roster (number → name) to enrich reports
6. **Web UI** — Simple viewer for game timeline + stats
