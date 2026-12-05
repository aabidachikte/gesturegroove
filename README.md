# GestureGroove

**Control Spotify with hand gestures and voice — no keyboard, phone, or remote required.**

GestureGroove is a local-first web application that reads a live webcam feed, extracts 21 hand landmarks with **MediaPipe**, classifies gestures using either a trained **scikit-learn** model or a deterministic geometric fallback, and maps recognized gestures to **Spotify Web API** playback actions. A browser voice interface and keyboard shortcuts provide additional, non-gesture controls.

![Python](https://img.shields.io/badge/python-3.9%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10%2B-4285F4)
![Spotify](https://img.shields.io/badge/Spotify-Web%20API-1DB954?logo=spotify&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-blue)

---

## Table of Contents

- [Overview](#overview)
- [Feature Highlights](#feature-highlights)
- [Gesture Controls](#gesture-controls)
- [How It Works](#how-it-works)
- [Quick Start](#quick-start)
- [Spotify Setup](#spotify-setup)
- [Using the Web App](#using-the-web-app)
- [Voice and Keyboard Controls](#voice-and-keyboard-controls)
- [Detection Tuning](#detection-tuning)
- [Custom Model Training](#custom-model-training)
- [Configuration Reference](#configuration-reference)
- [API Reference](#api-reference)
- [Project Structure](#project-structure)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)
- [Privacy and Security](#privacy-and-security)
- [Limitations](#limitations)
- [License and Acknowledgements](#license-and-acknowledgements)

---

## Overview

GestureGroove combines three layers:

1. **Perception** — MediaPipe Hands converts each webcam frame into 21 three-dimensional hand landmarks.
2. **Recognition** — landmarks are normalized (translation- and scale-invariant) and classified into a gesture. A trained model can be supplied; otherwise the app uses an explicit geometric classifier based on finger joint angles and pinch contact.
3. **Action** — recognized gestures trigger Spotify playback actions through an authenticated OAuth 2.0 session.

The result is a single-page experience that shows the live camera feed, the 21-landmark skeleton, prediction confidence, gesture stability, the currently playing track, and an activity log.

The application is designed to run **entirely on your machine**. Camera frames are sent only to the local FastAPI backend, and Spotify credentials never leave your environment.

---

## Feature Highlights

- **Five fixed gesture mappings** — play/pause, like, next, previous, and mute/unmute.
- **Noise-resistant recognition** — hand-quality gating, temporal stabilization, hysteresis, release-to-re-arm, and motion gating prevent accidental triggers.
- **Two recognition modes** — trained scikit-learn model (Random Forest, SVM, or MLP) or a built-in geometric fallback with no model artifact required.
- **Live webcam HUD** — landmark overlay, confidence bar, lock ring, finger-state readout, pinch diagnostics, and swipe feedback.
- **Voice control** — natural-language playback commands, live transcription, automatic sentence completion, and track/artist search.
- **Spotify integration** — OAuth 2.0, playback control, track search, volume, shuffle, and Liked Songs support.
- **Demo Mode** — full UI and gesture testing without Spotify credentials or a Premium account.
- **Keyboard shortcuts** — quick fallback controls for every primary action.
- **Standalone OpenCV runner** — optional native window for gesture recognition outside the browser.
- **Tested** — automated coverage for landmark parsing, gesture geometry, stability logic, training, and API behavior.

---

## Gesture Controls

The gesture-to-action mapping is intentionally fixed and is the same in the UI, the API, and the documentation.

| Gesture | Action | Spotify behavior |
| --- | --- | --- |
| `open_palm` | **Play / Pause** | Toggles playback with `PUT /v1/me/player/play` or `/pause` |
| `thumbs_up` | **Like Song** | Saves the current track to Liked Songs with `PUT /v1/me/library` |
| `two_fingers` | **Next Track** | Skips forward with `POST /v1/me/player/next` |
| `swipe_left` | **Previous Track** | Skips back with `POST /v1/me/player/previous` |
| `pinch` | **Mute / Unmute** | Sets volume to `0` and restores the previous level where supported |

### Performing each gesture

| Gesture | How to perform it | Notes |
| --- | --- | --- |
| **Open palm** | Hold all four fingers straight and spread, palm toward the camera. | Thumb position is flexible. Hold steady until the lock ring completes. |
| **Thumbs up** | Fold all four fingers and raise the thumb clearly above the index knuckle. | The thumb must be distinct from the index tip. |
| **Two fingers** | Raise the index and middle fingers; fold the ring and pinky. | This is always **Next Track** — a right swipe does not change it. |
| **Left swipe** | Open your hand and sweep it quickly toward **your left** (toward your left shoulder). | The mirrored camera sees this as decreasing wrist `x`. Defaults: at least `0.13` of the frame width within `900 ms`. |
| **Pinch** | Touch the thumb and index fingertips together and keep the index pointing away from the palm. | The other three fingers may relax. Hold briefly to lock. |

**Locking behavior:** a gesture fires once when it is acquired, then stays locked until you release the pose. This prevents a held hand from repeatedly toggling playback. The UI shows a lock ring while a gesture is being confirmed.

**Swipe behavior:** a left swipe is a motion event rather than a static pose. It is validated against frame-to-frame wrist movement, has its own cooldown, and keeps display priority for approximately 900 ms so an open palm does not flicker back during the swipe.

---

## How It Works

### End-to-end pipeline

```text
Browser webcam
    │  base64 JPEG frames
    ▼
POST /predict-frame
    │
    ▼
MediaPipe Hands  ──►  21 landmarks (x, y, z)
    │
    ├──► Normalization (wrist-centered, scale-normalized, 63 features)
    │        └──► Trained model (Random Forest / SVM / MLP)
    │             or geometric heuristic
    │
    └──► SwipeTracker (horizontal wrist displacement over time)
             │
             ▼
      GestureStabilizer (lock, hysteresis, release, swipe hold)
             │
             ▼
      { gesture, confidence, metadata }
             │
             ▼
POST /control  ──►  Spotify Web API (OAuth 2.0)
             │
             ▼
      { status, message, current_track }
```

The standalone OpenCV runner (`backend.ml.realtime_cv`) uses the same classifier and stabilization logic directly, then posts confident triggers to `/control`.

### Recognition safeguards

A single noisy frame can never fire a Spotify action. Every prediction passes through the following gates:

1. **Hand-quality gate** — tiny, clipped, or low-confidence landmark sets are rejected before classification, so background noise cannot become a false open palm.
2. **Explicit finger geometry** — each non-thumb finger is classified as `extended`, `partial`, or `folded` using joint straightness. This is more reliable than raw wrist-to-tip distance and works when the hand is tilted.
3. **Pinch validation** — a pinch requires the thumb and index tips to be the closest contact and the index to point away from the palm. The remaining fingers may be relaxed, which supports natural pinches rather than only an "OK sign".
4. **Stability** — the same pose must be predicted for `GESTURE_STABLE_FRAMES` consecutive frames before it locks.
5. **Hysteresis** — a locked pose tolerates a small confidence dip; acquiring a new pose still requires the full confidence threshold.
6. **Release to re-arm** — a held gesture fires exactly once. You must break the pose for `GESTURE_RELEASE_FRAMES` frames before it can fire again.
7. **Motion gate** — static poses do not lock while the hand is moving, which prevents open-palm flicker during a swipe.
8. **Swipe cooldown** — a single continuous swipe cannot fire Previous Track twice.

The `/predict` response exposes the full decision metadata (`stable`, `stability`, `frames_held`, `needs_release`, `swipe_detected`, `swipe_hold`, `moving`, `rejected_pinch`, `pinch`, `pose`, `probabilities`) to make tuning straightforward.

---

## Quick Start

### Prerequisites

- **Python 3.9+** (3.9–3.12 recommended for MediaPipe compatibility)
- A working **webcam**
- **Google Chrome, Microsoft Edge, or Safari** for the voice interface
- Optional: **Spotify Premium** and an active Spotify device for live playback control

### 1. Install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Configure Spotify (optional)

```bash
cp .env.example .env
```

Fill in `SPOTIFY_CLIENT_ID` and `SPOTIFY_CLIENT_SECRET` from the [Spotify Developer Dashboard](https://developer.spotify.com/dashboard), and register this exact redirect URI in your Spotify app:

```text
http://127.0.0.1:8000/callback
```

If credentials are absent, or `SPOTIFY_DEMO_MODE=true`, the app starts in **Demo Mode** with simulated playback so the camera, gesture pipeline, voice UI, and controls can be tested immediately.

> Live playback requires a Spotify **Premium** account and an **active device** (desktop app, web player, or phone). A free account can authorize the app but cannot be remotely controlled through the Web API.

### 3. Run the application

```bash
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in your browser:

1. Click **Connect Spotify** (or use Demo Mode).
2. Click **Start Webcam** and allow camera access.
3. Hold a gesture until the lock ring completes.

The first run downloads the MediaPipe hand-landmarker model into `models/hand_landmarker.task` automatically.

### 4. Optional: standalone OpenCV window

```bash
python -m backend.ml.realtime_cv --api-url http://127.0.0.1:8000
```

This opens a native OpenCV window, draws the landmark skeleton, and sends confident triggers to the running FastAPI server.

---

## Spotify Setup

### Create a Spotify application

1. Sign in to the [Spotify Developer Dashboard](https://developer.spotify.com/dashboard).
2. Create a new app.
3. Open **Edit settings → Redirect URIs** and add:
   ```text
   http://127.0.0.1:8000/callback
   ```
4. Copy the **Client ID** and **Client Secret** into `.env`.
5. If your app is in Development Mode, add your Spotify account under **Users and Access**.

### Required OAuth scopes

GestureGroove requests the following scopes during authorization:

| Scope | Purpose |
| --- | --- |
| `user-read-playback-state` | Read the active device, volume, and playback state |
| `user-modify-playback-state` | Play, pause, skip, set volume, and search/play tracks |
| `user-read-currently-playing` | Display the current track and progress |
| `user-library-modify` | Save tracks to Liked Songs |
| `user-library-read` | Check whether the current track is already liked |

### Liked Songs endpoint

Spotify deprecated the legacy `PUT /v1/me/tracks` endpoint, which now returns **403 Forbidden** for newer applications. GestureGroove uses the current library API:

```text
PUT /v1/me/library?uris=spotify:track:{track_id}
GET /v1/me/library/contains?uris=spotify:track:{track_id}
```

A legacy fallback is retained for older apps with extended quota access.

### Authorization flow

- Visit `/auth/login` to start the OAuth redirect.
- Spotify returns to `/callback`, where the code is exchanged for an access token.
- Tokens are persisted in `.spotify_token.json` (gitignored).
- Visit `/auth/logout` or use the UI disconnect button to remove the stored token.

> Use `http://127.0.0.1:8000`, not `http://localhost:8000`, so the browser origin matches the redirect URI registered in the Spotify dashboard. If the browser drops the callback query string, open `/auth/login` in your system browser rather than an in-app browser.

---

## Using the Web App

The single-page interface is organized into four sections:

1. **Live camera** — webcam preview, landmark skeleton, gesture name, confidence, stability, and pinch/finger diagnostics.
2. **Now playing** — album art, track metadata, progress, transport controls, volume, shuffle, and like state.
3. **Voice** — microphone toggle, live transcript, status messages, and clickable command examples.
4. **Reference and activity** — gesture guide, fixed mapping, and a timestamped action log.

Header status badges indicate Spotify configuration, authentication, and Demo Mode. The app polls `/health` and `/spotify/current` every five seconds to keep playback state in sync.

---

## Voice and Keyboard Controls

### Voice

The voice interface uses the browser **Web Speech API** (Chrome, Edge, and Safari). It displays interim results while you speak, keeps the last phrase visible while listening, and automatically commits a command after a short pause or final punctuation — no stop button is required between commands.

| Intent | Example phrases |
| --- | --- |
| Play / pause / resume | “play”, “pause”, “resume”, “stop the music” |
| Next track | “next”, “skip”, “forward”, “next song” |
| Previous track | “back”, “previous”, “go back”, “rewind” |
| Like | “like”, “love this song”, “favorite”, “save this song”, “add to liked songs” |
| Mute / unmute | “mute”, “silence”, “unmute”, “turn the sound off” |
| Volume up / down | “volume up”, “louder”, “turn it up”, “volume down”, “quieter”, “turn it down” |
| Set volume | “volume to 40”, “set volume to seventy” |
| Shuffle | “shuffle”, “shuffle on”, “shuffle off” |
| Play a named track | “play Bohemian Rhapsody”, “play the song Starboy by The Weeknd” |
| Play an artist | “play artist Dua Lipa” |
| Help | “help”, “what can I say” |
| Stop listening | “stop listening”, “turn off voice” |

Named playback searches Spotify for a track first and falls back to an artist match. In Demo Mode, the search is performed against the built-in demo catalog.

> Speech recognition availability and accuracy depend on the browser and may use the browser vendor's speech service. The app itself does not upload audio to the local backend.

### Keyboard shortcuts

| Key | Action |
| --- | --- |
| `Space` | Play / pause |
| `←` | Previous track |
| `→` | Next track |
| `L` | Like the current track |
| `M` | Mute / unmute |
| `V` | Start or stop voice listening |

Shortcuts are ignored while typing in an input or content-editable field.

---

## Detection Tuning

All detection settings live in `.env` and are read at startup. Restart the server after changing them.

| Variable | Default | Description |
| --- | --- | --- |
| `GESTURE_MODEL_PATH` | `models/gesture_classifier.joblib` | Path to a trained model bundle. If missing, the geometric fallback is used. |
| `GESTURE_CONFIDENCE_THRESHOLD` | `0.70` | Minimum confidence required to acquire a gesture. |
| `GESTURE_COOLDOWN_SECONDS` | `1.5` | Server-side cooldown between non-forced `/control` actions. |
| `GESTURE_STABLE_FRAMES` | `5` | Consecutive matching frames required before a gesture fires. Raise to reduce accidental triggers. |
| `GESTURE_RELEASE_FRAMES` | `3` | Frames away from a locked pose before it can fire again. |
| `GESTURE_HYSTERESIS` | `0.08` | Confidence drop tolerated while a gesture remains locked. |
| `SWIPE_THRESHOLD` | `0.13` | Horizontal wrist travel as a fraction of frame width required for a left swipe. |
| `SWIPE_WINDOW_MS` | `900` | Time window in which the swipe travel must occur. |
| `SWIPE_COOLDOWN_MS` | `1000` | Minimum time between swipe triggers. |
| `PINCH_ENTER_RATIO` | `0.20` | Maximum thumb–index tip distance ÷ palm size to acquire a pinch. Lower is stricter. |
| `PINCH_EXIT_RATIO` | `0.30` | Looser release threshold so a held pinch does not drop. |
| `MIN_FINGER_STRAIGHTNESS` | `0.30` | Soft straightness requirement for the other fingers; a firm tip-to-tip pinch is valid even when they are relaxed. |

### Practical tuning tips

- **Too many accidental triggers:** increase `GESTURE_STABLE_FRAMES` (for example, `7`) and make sure only one hand is in frame.
- **Gestures feel unresponsive:** decrease `GESTURE_STABLE_FRAMES` slightly or improve lighting and camera distance.
- **Swipe does not register:** lower `SWIPE_THRESHOLD` or increase `SWIPE_WINDOW_MS`. Perform the swipe across the middle of the frame at a consistent speed.
- **Pinch triggers too easily:** lower `PINCH_ENTER_RATIO` (for example, `0.16`).
- **Pinch is hard to trigger:** raise `PINCH_ENTER_RATIO` slightly and ensure the thumb and index tips visibly touch while the index points forward.
- **Double triggers:** raise `GESTURE_RELEASE_FRAMES` or the relevant cooldown value.

---

## Custom Model Training

The geometric classifier is sufficient for immediate use, but a trained model can improve recognition for your own hand, camera, and lighting conditions.

### 1. Collect a dataset

```bash
python -m backend.ml.collect_data --output data/gestures.csv
```

The OpenCV collector shows a live landmark overlay. Press the number keys to label samples:

| Key | Class |
| --- | --- |
| `1` | `open_palm` |
| `2` | `thumbs_up` |
| `3` | `two_fingers` |
| `4` | `pinch` |
| `5` | `neutral` |
| `q` | Quit and save |

Aim for a few hundred samples per class, varying hand position, distance, angle, and lighting.

To verify the training pipeline without recording samples:

```bash
python -m backend.ml.collect_data --synthetic --output data/gestures.csv
```

### 2. Train a classifier

```bash
python -m backend.ml.train_model \
  --data data/gestures.csv \
  --model best \
  --output models/gesture_classifier.joblib
```

Options:

| Flag | Values | Description |
| --- | --- | --- |
| `--data` | path | Input CSV of labeled landmarks. |
| `--output` | path | Destination joblib bundle. |
| `--model` | `best`, `rf`, `svm`, `mlp` | Train one family or benchmark all three and keep the best. |
| `--test-size` | float | Hold-out fraction for evaluation (default `0.2`). |

The saved bundle contains the fitted pipeline, class labels, model type, and evaluation metrics. On the next server start, `/health` reports the loaded model type and `using_trained_model: true`.

---

## Configuration Reference

| Variable | Default | Description |
| --- | --- | --- |
| `SPOTIFY_CLIENT_ID` | — | Spotify application client ID. |
| `SPOTIFY_CLIENT_SECRET` | — | Spotify application client secret. |
| `SPOTIFY_REDIRECT_URI` | `http://127.0.0.1:8000/callback` | Must exactly match the redirect URI registered in Spotify. |
| `SPOTIFY_DEMO_MODE` | `false` | Use simulated playback without Spotify. |
| `SPOTIFY_TOKEN_PATH` | `.spotify_token.json` | Location of the persisted OAuth token. |
| `GESTURE_MODEL_PATH` | `models/gesture_classifier.joblib` | Trained model bundle path. |
| `HOST` | `127.0.0.1` | Server bind host. |
| `PORT` | `8000` | Server port. |

See [Detection Tuning](#detection-tuning) for gesture and swipe settings.

> `.env` and `.spotify_token.json` are gitignored. Never commit real credentials.

---

## API Reference

Base URL: `http://127.0.0.1:8000`

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/` | Serve the web application. |
| `GET` | `/health` | Server, model, and Spotify status. |
| `GET` | `/gesture-map` | Gesture mapping, action labels, and stability settings. |
| `GET` | `/auth/login` | Redirect to Spotify OAuth authorization. |
| `GET` | `/callback` | Spotify OAuth callback. |
| `GET` | `/auth/status` | Current configuration and authentication state. |
| `POST` | `/auth/logout` | Remove the stored Spotify token. |
| `GET` | `/spotify/current` | Current track, device, volume, and like state. |
| `POST` | `/predict` | Classify 21 landmarks supplied by the client. |
| `POST` | `/predict-frame` | Extract landmarks from a base64 webcam frame and classify. |
| `POST` | `/control` | Execute a Spotify action. |

### `GET /health`

```json
{
  "status": "ok",
  "model_type": "heuristic_fallback",
  "using_trained_model": false,
  "spotify_configured": true,
  "spotify_authenticated": true,
  "demo_mode": false
}
```

`model_type` is `heuristic_fallback` when no trained artifact is present.

### `GET /gesture-map`

Returns the fixed gesture mappings, display labels, help text, and current stability settings. This endpoint is the UI's source of truth.

### `POST /predict`

Classify 21 landmarks. Accepts objects (`{x, y, z}`) or `[x, y, z]` arrays.

**Request**

```json
{
  "landmarks": [
    { "x": 0.50, "y": 0.80, "z": 0.0 }
  ],
  "session_id": "browser-webcam",
  "timestamp_ms": 1732784000000
}
```

**Response**

```json
{
  "gesture": "open_palm",
  "confidence": 0.94,
  "metadata": {
    "model_type": "heuristic_fallback",
    "using_trained_model": false,
    "action": "play_pause",
    "is_confident": true,
    "confidence_threshold": 0.7,
    "swipe_detected": false,
    "swipe_hold": false,
    "delta_x": 0.0,
    "hand_speed": 0.0,
    "moving": false,
    "stable": true,
    "stability": 1.0,
    "frames_held": 5,
    "needs_release": true,
    "rejected_pinch": false,
    "pose": {
      "finger_states": ["extended", "extended", "extended", "extended"],
      "pinch_ratio": 0.75,
      "pinch_index_reach": 1.89,
      "pinch_contact": false,
      "hand_quality": { "valid": true }
    },
    "pinch": {
      "tip_ratio": 0.75,
      "valid": false,
      "enter_ratio": 0.2,
      "exit_ratio": 0.3
    },
    "probabilities": {
      "open_palm": 0.9,
      "thumbs_up": 0.03,
      "two_fingers": 0.03,
      "pinch": 0.03,
      "neutral": 0.03
    }
  }
}
```

`is_confident` is true only on the frame where a gesture (or swipe) fires. Holding the pose keeps `stable: true` and `needs_release: true` but does not fire again.

### `POST /predict-frame`

Extract landmarks from a base64-encoded JPEG/PNG frame and classify them.

```json
{
  "image": "data:image/jpeg;base64,...",
  "session_id": "browser-webcam",
  "timestamp_ms": 1732784000000
}
```

Returns `{ hand_detected, landmarks, handedness, gesture, confidence, metadata }`. If the hand is missing, clipped, or too small, `hand_detected` is `false` and `metadata.hand_reason` explains why (`no_hand` or `low_quality`).

### `POST /control`

Execute a Spotify action from a gesture and/or an explicit action name. `force: true` bypasses the server-side cooldown.

**Request**

```json
{
  "gesture": "two_fingers",
  "action": "next_track",
  "force": false,
  "value": null
}
```

Either `gesture` or `action` is required. Supported actions:

`play_pause`, `like_track`, `next_track`, `previous_track`, `toggle_mute`, `volume_up`, `volume_down`, `set_volume`, `shuffle`, `set_shuffle`, `play_track`, `play_artist`.

`value` is required for `set_volume` (0–100) and for `play_track` / `play_artist` (a track or artist name). `set_shuffle` accepts a boolean or natural on/off value.

**Response**

```json
{
  "status": "executed",
  "action": "next_track",
  "gesture": "two_fingers",
  "message": "Skipped to next track.",
  "current_track": {
    "is_playing": true,
    "track_id": "4uLU6hMCjMI75M1A2tKUQC",
    "name": "Blinding Lights",
    "artists": ["The Weeknd"],
    "album": "After Hours",
    "album_art_url": "https://...",
    "duration_ms": 200040,
    "progress_ms": 12000,
    "volume_percent": 65,
    "is_muted": false,
    "is_liked": false,
    "shuffle_state": false,
    "device_name": "Web Player",
    "supports_volume": true,
    "demo_mode": false,
    "authenticated": true
  }
}
```

Possible `status` values include `executed`, `cooldown`, `auth_required`, `no_track`, `unsupported`, `no_device`, `no_query`, `not_found`, and `error`.

---

## Project Structure

```text
gesturegroove/
├── backend/
│   ├── __init__.py
│   ├── config.py              # Settings, gesture mapping, labels, help text
│   ├── landmarks.py           # Landmark parsing, finger geometry, pinch metrics, swipe tracker
│   ├── gesture_state.py       # Stability, hysteresis, release-to-re-arm, swipe handling
│   ├── spotify_client.py      # OAuth, playback, search, library, Demo Mode
│   ├── main.py                # FastAPI app, endpoints, OAuth callback, static UI
│   └── ml/
│       ├── __init__.py
│       ├── detector.py        # MediaPipe extractor, classifier, heuristic fallback
│       ├── collect_data.py    # Interactive webcam dataset collector
│       ├── train_model.py     # Random Forest / SVM / MLP training and evaluation
│       └── realtime_cv.py     # Standalone OpenCV recognition window
├── frontend/
│   ├── index.html             # Single-page web UI
│   ├── styles.css             # UI styling and layout
│   └── app.js                 # Camera loop, predictions, voice, controls, HUD
├── tests/
│   ├── test_landmarks.py
│   ├── test_gesture_state.py
│   ├── test_detection_quality.py
│   ├── test_training.py
│   └── test_api.py
├── data/                      # Collected gesture CSV datasets (runtime)
├── models/                    # Trained joblib bundles and MediaPipe task model
├── .env.example
├── .gitignore
├── requirements.txt
├── pyproject.toml
├── LICENSE
└── README.md
```

---

## Testing

Run the full suite from the project root:

```bash
pytest -v
```

Or with the project virtual environment:

```bash
.venv/bin/python -m pytest -v
```

The tests cover landmark parsing and normalization, finger-state and pinch geometry, stability and hysteresis, swipe detection and display hold, training pipeline behavior, and API integration for prediction, control mapping, and voice-only actions.

---

## Troubleshooting

### Spotify stays in Demo Mode

The app falls back to Demo Mode when credentials are missing. Verify:

1. `.env` exists in the project root next to `requirements.txt`.
2. `SPOTIFY_CLIENT_ID` and `SPOTIFY_CLIENT_SECRET` are set.
3. The server was restarted after editing `.env`.
4. `/health` reports `"spotify_configured": true`.
5. Your Spotify account is added under **Users and Access** if the app is in Development Mode.

### “No authorization code” on the callback

This usually means the browser dropped the query string or the redirect URI does not match exactly. Use `http://127.0.0.1:8000/callback` in both `.env` and the Spotify dashboard, and open `/auth/login` in a full browser rather than an in-app browser.

### Authorization succeeds but playback does not change

- Spotify **Premium** is required for remote playback control.
- A device must be active: open Spotify on desktop, web, or mobile and start playback once.
- The app cannot control a free account through the Web API.

### Liking returns `403 Forbidden`

Spotify deprecated `PUT /v1/me/tracks`. GestureGroove uses `PUT /v1/me/library`; make sure the app has the `user-library-modify` scope and that the track is currently playing. If using an older app with extended quota, the legacy fallback is retained.

### The camera does not start

- Grant camera permission to `http://127.0.0.1:8000` in the browser.
- Close other applications that may hold the camera.
- Verify the device works in another app, then reload the page.

### Gestures trigger too easily or not at all

See [Detection Tuning](#detection-tuning). In particular, adjust `GESTURE_STABLE_FRAMES`, `SWIPE_THRESHOLD`, `SWIPE_WINDOW_MS`, and `PINCH_ENTER_RATIO`. Ensure only one hand is in frame and that lighting is reasonable.

### Pinch or swipe does not register

- **Pinch:** touch the thumb and index tips visibly, point the index away from the palm, and hold for about five frames.
- **Swipe:** use an open hand, move across the middle of the frame, and complete the motion within the configured window. The camera view is mirrored, so move toward your own left.
- **Swipe moves the wrong way:** confirm you are using the browser UI, which mirrors the capture before sending frames.

### Voice does not work

- Use Chrome, Edge, or Safari.
- Grant microphone permission.
- Speech recognition may require network access, depending on the browser.
- If the browser blocks the API, the voice badge changes to **Blocked**.

### MediaPipe installation fails

MediaPipe has platform and Python-version constraints. Use Python 3.9–3.12 in a clean virtual environment and reinstall requirements. On Apple Silicon, prefer a recent Python build and the latest `mediapipe` wheel.

### Model file is missing

This is expected on a fresh checkout. The app uses the geometric fallback and `/health` reports `model_type: "heuristic_fallback"`. Train a model with `backend.ml.train_model` to enable the learned classifier.

---

## Privacy and Security

- **Local processing:** webcam frames are sent only to the local FastAPI server. MediaPipe inference runs on your machine.
- **Credentials:** Spotify client credentials live in `.env`; OAuth tokens live in `.spotify_token.json`. Both are gitignored.
- **No telemetry:** the application does not phone home.
- **Browser speech:** the Web Speech API may use the browser vendor's speech service. Audio is not uploaded to the GestureGroove backend.
- **Secret hygiene:** if a client secret is ever exposed in chat, a screenshot, or a commit, rotate it in the Spotify Developer Dashboard.

---

## Limitations

- Designed for a single hand and five fixed gestures.
- Recognition quality depends on lighting, camera distance, background clutter, and hand orientation.
- Live playback requires Spotify Premium and an active device.
- Voice recognition depends on browser support and may vary by platform and network.
- The MediaPipe task model is downloaded on first use and cached in `models/`.

---

## License and Acknowledgements

Released under the **MIT License**. See [LICENSE](LICENSE).

Built with:

- [MediaPipe](https://developers.google.com/mediapipe) for hand landmark detection
- [FastAPI](https://fastapi.tiangolo.com/) and [Uvicorn](https://www.uvicorn.org/) for the backend
- [scikit-learn](https://scikit-learn.org/) for model training
- [Spotify Web API](https://developer.spotify.com/documentation/web-api) for playback control
- The browser Web Speech API for voice commands
