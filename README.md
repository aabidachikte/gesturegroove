# GestureGroove — AI Gesture-Controlled Spotify

Control your Spotify playback without touching your phone or keyboard. **GestureGroove** uses **MediaPipe** to extract 21 3D hand landmarks from a live webcam feed, normalizes coordinates for scale and translation invariance, classifies custom hand gestures with a trained **scikit-learn** model (Random Forest / SVM / MLP), and maps recognized gestures to **Spotify Web API** actions.

---

## Gesture-to-Spotify Mapping

| Gesture | Action | Spotify Web API Behavior |
| --- | --- | --- |
| `open_palm` | **Play / Pause** | Toggles playback (`PUT /v1/me/player/play` or `pause`) |
| `thumbs_up` | **Like Song** | Saves current track to Liked Songs (`PUT /v1/me/library`) |
| `two_fingers` | **Next Track** | Skips to the next track (`POST /v1/me/player/next`) |
| `swipe_left` | **Previous Track** | Skips to the previous track (`POST /v1/me/player/previous`) |
| `pinch` | **Mute / Unmute** | Mutes (`volume_percent=0`) and restores previous volume where supported |

**Exact left-swipe gesture:** open your hand and move it quickly to **your left** (toward your left shoulder). The mirrored camera sees this as a decrease in wrist `x` of at least `0.13` within `900 ms`, with consistent frame-to-frame motion. It triggers **Previous Track**. **Next Track is always two fingers** — that mapping is fixed and is not changed by a right swipe.

### Noise-free gesture locking

A single noisy frame can no longer fire an action. Every prediction goes through `backend/gesture_state.py`:

1. **Hand-quality gate** — tiny, clipped, or low-confidence landmark sets are discarded before classification, so background noise cannot become a false open palm.
2. **Explicit finger states** — each finger is measured by joint straightness (`extended` / `partial` / `folded`). Open palm needs all four extended; two fingers needs exactly index + middle; thumbs-up needs all four folded and the thumb raised. Pinch needs the thumb and index tips to be the closest contact with the index pointing away from the palm; the other three fingers may relax.
3. **Stability** — the same pose must be predicted for `GESTURE_STABLE_FRAMES` consecutive frames before it locks.
4. **Hysteresis** — keeping a locked pose tolerates a small confidence dip; acquiring a new one needs the full threshold.
5. **Release to re-arm** — holding a gesture fires exactly once. You must break the pose for `GESTURE_RELEASE_FRAMES` frames before it can fire again.
6. **Motion gate & swipe hold** — static poses do not lock while the hand is moving, and `swipe_left` keeps display priority for ~900 ms so an open palm does not flicker back during or after the swipe.

The UI shows a lock ring while a pose is being confirmed, plus live finger states and pinch ratio. Debug fields in `/predict` metadata (`stability`, `stable`, `needs_release`, `rejected_pinch`, `pose`, `moving`, `swipe_hold`) make tuning straightforward.

### Voice & keyboard controls

The web UI supports the Web Speech API (Chrome, Edge, Safari). Speech is shown live while you talk, the last phrase stays on screen while listening, and the command finishes automatically after a short pause or final punctuation — no stop button needed between commands.

Say **“play” / “pause” / “resume”**, **“next” / “skip” / “back”**, **“like this song”**, **“mute” / “unmute”**, **“volume up” / “volume down” / “volume to 40” / “louder”**, **“shuffle” / “shuffle on” / “shuffle off”**, or **“help”**. To search and play, say **“play Bohemian Rhapsody”**, **“play the song Starboy by The Weeknd”**, or **“play artist Dua Lipa”**. Spotify is searched for the named track first (with an artist fallback); Demo Mode searches the built-in demo tracks. The clickable command chips work as a fallback. Keyboard shortcuts: `Space` play/pause, `←`/`→` skip, `L` like, `M` mute, `V` voice.

---

## Architecture

```text
Webcam (Browser / OpenCV)
   │
   ▼
MediaPipe Hands (21 landmarks: x, y, z)
   │
   ├──▶ Coordinate Normalization (wrist-centered + scale-normalized, 63 features)
   │       └──▶ Custom ML Classifier (Random Forest / SVM / MLP)
   │
   └──▶ Temporal Motion Tracker (horizontal wrist displacement for swipe_left)
           │
           ▼
   POST /predict  ──▶ { gesture, confidence, metadata }
           │
           ▼
   POST /control  ──▶ Spotify Web API (OAuth 2.0) ──▶ { status, current_track }
```

### Project Structure

```text
gesturegroove/
├── backend/
│   ├── __init__.py
│   ├── config.py              # Environment configuration & gesture mapping
│   ├── landmarks.py           # Landmark normalization, pinch geometry & swipe tracking
│   ├── gesture_state.py       # Stability, hysteresis and release-to-re-arm logic
│   ├── spotify_client.py      # Spotify OAuth, playback, search & Demo Mode
│   ├── main.py                # FastAPI server (/predict, /control, /predict-frame, OAuth, UI)
│   └── ml/
│       ├── __init__.py
│       ├── detector.py        # MediaPipe hand extractor + trained model loader
│       ├── collect_data.py    # Interactive OpenCV webcam dataset collector
│       ├── train_model.py     # Train & evaluate Random Forest, SVM, and MLP classifiers
│       └── realtime_cv.py     # Standalone OpenCV real-time webcam recognizer
├── frontend/
│   ├── index.html             # Live webcam + Spotify controller web UI
│   ├── styles.css
│   └── app.js
├── tests/
│   ├── test_landmarks.py
│   ├── test_gesture_state.py
│   ├── test_detection_quality.py
│   ├── test_training.py
│   └── test_api.py
├── data/                      # Collected gesture CSV datasets (gitignored raw files)
├── models/                    # Trained joblib classifier artifacts
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Create a Virtual Environment & Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Configure Spotify OAuth (Optional for Demo Mode)

1. Go to the [Spotify Developer Dashboard](https://developer.spotify.com/dashboard) and create an app.
2. Add the redirect URI:
   ```text
   http://127.0.0.1:8000/callback
   ```
3. Copy `.env.example` to `.env` and fill in your credentials:
   ```bash
   cp .env.example .env
   ```
   > **Note:** If `SPOTIFY_CLIENT_ID` and `SPOTIFY_CLIENT_SECRET` are not configured (or `SPOTIFY_DEMO_MODE=true`), GestureGroove starts in **Demo Mode** with simulated playback state so you can test the webcam, ML pipeline, and UI immediately. Live Spotify playback control requires a **Spotify Premium** account and an active Spotify device.

#### Tuning detection (optional)

All stability knobs live in `.env` (see `.env.example`):

| Variable | Default | Meaning |
| --- | --- | --- |
| `GESTURE_STABLE_FRAMES` | `5` | Consecutive matching frames required before a gesture fires. Raise it if triggers still feel twitchy. |
| `GESTURE_RELEASE_FRAMES` | `3` | Frames away from the pose before it can fire again. |
| `GESTURE_HYSTERESIS` | `0.08` | Confidence drop tolerated while a gesture is locked. |
| `SWIPE_THRESHOLD` | `0.13` | Horizontal wrist travel (fraction of frame width) needed for a left swipe. Lower = easier to trigger. |
| `SWIPE_WINDOW_MS` | `900` | Time window in which the swipe travel must happen. |
| `SWIPE_COOLDOWN_MS` | `1000` | Minimum time between swipe triggers; also prevents one long swipe from firing twice. |
| `PINCH_ENTER_RATIO` | `0.20` | Max thumb–index tip distance ÷ palm size to *acquire* a pinch. Lower = stricter. |
| `PINCH_EXIT_RATIO` | `0.30` | Looser release threshold to avoid dropping a valid pinch. |
| `MIN_FINGER_STRAIGHTNESS` | `0.30` | Soft requirement for the other fingers; a firm tip-to-tip pinch is valid even when they are relaxed. |

#### Spotify won't connect?

The app silently falls back to Demo Mode when credentials are missing. Check these in order:

1. `cp .env.example .env` **in the project root** (next to `requirements.txt`), then set `SPOTIFY_CLIENT_ID` and `SPOTIFY_CLIENT_SECRET` from your [Spotify Developer Dashboard](https://developer.spotify.com/dashboard) app.
2. In the same dashboard app, open **Edit settings → Redirect URIs**, add **exactly** `http://127.0.0.1:8000/callback`, and save. If your `.env` sets a different `SPOTIFY_REDIRECT_URI`, that exact value must be registered instead.
3. Restart the server after editing `.env` — environment files are read once at startup.
4. Visit `http://127.0.0.1:8000/health`: `spotify_configured` must be `true`. Then the **Connect Spotify** button appears in the header.
5. Use **http://127.0.0.1:8000**, not `localhost`, so the browser and Spotify redirect agree with the registered URI.
6. Playback control requires a **Premium** account and an active Spotify device (desktop, web player, etc.). A free account can authorize but cannot be remote-controlled through the Web API.

The UI now shows a **Setup needed** badge and an inline hint when credentials are absent, so this state is no longer silent.

### 3. Collect Your Custom Gesture Dataset

Use the interactive OpenCV + MediaPipe collector to record labeled 21-landmark samples from your webcam:

```bash
python -m backend.ml.collect_data --output data/gestures.csv
```

Press the number keys shown in the overlay to capture samples for each class (`open_palm`, `thumbs_up`, `two_fingers`, `pinch`, `neutral`), and press `q` to quit.

> Want to verify the training pipeline before recording webcam samples? Generate a small synthetic dataset with:
> ```bash
> python -m backend.ml.collect_data --synthetic --output data/gestures.csv
> ```

### 4. Train the ML Classifier (Random Forest / SVM / MLP)

Train and compare Random Forest, SVM (RBF), and MLP classifiers on your collected dataset:

```bash
python -m backend.ml.train_model --data data/gestures.csv --model best --output models/gesture_classifier.joblib
```

You can also force a specific model family with `--model rf`, `--model svm`, or `--model mlp`.

### 5. Run the Backend & Web App

```bash
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in your browser:
1. Click **Connect Spotify** (or use **Demo Mode**).
2. Click **Start Webcam** to stream frames to the MediaPipe backend, view the 21-landmark skeleton, and control playback with gestures.

### 6. Optional: Standalone OpenCV Real-Time Window

Run gesture detection directly in a native OpenCV window (sending triggers to the running FastAPI server):

```bash
python -m backend.ml.realtime_cv --api-url http://127.0.0.1:8000
```

---

## API Reference

### `POST /predict`
Classify 21 normalized or raw MediaPipe hand landmarks.

**Request:**
```json
{
  "landmarks": [
    {"x": 0.5, "y": 0.8, "z": 0.0}
  ],
  "session_id": "browser-1",
  "timestamp_ms": 1732784000000
}
```
*(Accepts 21 objects `{x, y, z}` or 21 `[x, y, z]` arrays.)*

**Response:**
```json
{
  "gesture": "open_palm",
  "confidence": 0.94,
  "metadata": {
    "model_type": "RandomForestClassifier",
    "action": "play_pause",
    "is_confident": true,
    "swipe_detected": false,
    "probabilities": {
      "open_palm": 0.94,
      "thumbs_up": 0.03,
      "two_fingers": 0.02,
      "pinch": 0.01
    }
  }
}
```

### `POST /control`
Trigger a Spotify playback action from a gesture and/or explicit action name.

**Request:**
```json
{
  "gesture": "two_fingers",
  "action": "next_track",
  "value": null
}
```
`value` (0–100) is only used by `set_volume` from the volume slider or a spoken “volume to 40”. Voice/keyboard actions are `play_pause`, `like_track`, `next_track`, `previous_track`, `toggle_mute`, `volume_up`, `volume_down`, `set_volume`, and `shuffle`; the five gesture mappings above are unchanged.

**Response:**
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
    "album_art_url": "...",
    "duration_ms": 200040,
    "progress_ms": 12000,
    "volume_percent": 65,
    "is_muted": false,
    "is_liked": false,
    "device_name": "Web Player",
    "demo_mode": false
  }
}
```

### Additional Endpoints
- `GET /health` — Server, ML model, and Spotify integration status
- `GET /gesture-map` — Gesture → action mapping, action labels, and stability settings (UI guide source of truth)
- `GET /auth/login` — Redirects to Spotify OAuth authorization page
- `GET /callback` — Spotify OAuth callback handler
- `GET /auth/status` — Current Spotify authentication and demo mode state
- `GET /spotify/current` — Currently playing Spotify track & device state
- `POST /predict-frame` — Accepts a base64-encoded webcam frame, extracts 21 landmarks with MediaPipe, and returns `{hand_detected, landmarks, gesture, confidence, metadata}`

---

## Running Tests

```bash
pytest -v
```
