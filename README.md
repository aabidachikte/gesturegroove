# GestureGroove — AI Gesture-Controlled Spotify

Control your Spotify playback without touching your phone or keyboard. **GestureGroove** uses **MediaPipe** to extract 21 3D hand landmarks from a live webcam feed, normalizes coordinates for scale and translation invariance, classifies custom hand gestures with a trained **scikit-learn** model (Random Forest / SVM / MLP), and maps recognized gestures to **Spotify Web API** actions.

---

## Gesture-to-Spotify Mapping

| Gesture | Action | Spotify Web API Behavior |
| --- | --- | --- |
| `open_palm` | **Play / Pause** | Toggles playback (`PUT /v1/me/player/play` or `pause`) |
| `thumbs_up` | **Like Song** | Saves current track to Liked Songs (`PUT /v1/me/tracks`) |
| `two_fingers` | **Next Track** | Skips to the next track (`POST /v1/me/player/next`) |
| `swipe_left` | **Previous Track** | Skips to the previous track (`POST /v1/me/player/previous`) |
| `pinch` | **Mute / Unmute** | Mutes (`volume_percent=0`) and restores previous volume where supported |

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
│   ├── landmarks.py           # 21-landmark normalization & swipe detection
│   ├── spotify_client.py      # Spotify OAuth 2.0 & Web API playback controls (+ Demo Mode)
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
  "action": "next_track"
}
```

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
