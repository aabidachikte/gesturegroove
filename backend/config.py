"""Configuration and gesture-to-action mappings for GestureGroove."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

GESTURE_CLASSES = (
    "open_palm",
    "thumbs_up",
    "two_fingers",
    "swipe_left",
    "pinch",
    "neutral",
)

GESTURE_TO_ACTION: Dict[str, str] = {
    "open_palm": "play_pause",
    "thumbs_up": "like_track",
    "two_fingers": "next_track",
    "swipe_left": "previous_track",
    "pinch": "toggle_mute",
}

ACTION_LABELS: Dict[str, str] = {
    "play_pause": "Play / Pause",
    "like_track": "Like Song",
    "next_track": "Next Track",
    "previous_track": "Previous Track",
    "toggle_mute": "Mute / Unmute",
}


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    spotify_client_id: str
    spotify_client_secret: str
    spotify_redirect_uri: str
    spotify_demo_mode: bool
    spotify_token_path: Path
    model_path: Path
    confidence_threshold: float
    cooldown_seconds: float
    swipe_threshold: float
    swipe_window_ms: int
    host: str
    port: int

    @property
    def spotify_configured(self) -> bool:
        """Return True when Spotify OAuth client credentials are present."""
        return bool(self.spotify_client_id and self.spotify_client_secret)


def load_settings() -> Settings:
    """Load runtime configuration from environment variables."""
    model_raw = os.getenv("GESTURE_MODEL_PATH", "models/gesture_classifier.joblib")
    model_path = Path(model_raw)
    if not model_path.is_absolute():
        model_path = BASE_DIR / model_path

    token_raw = os.getenv("SPOTIFY_TOKEN_PATH", ".spotify_token.json")
    token_path = Path(token_raw)
    if not token_path.is_absolute():
        token_path = BASE_DIR / token_path

    return Settings(
        spotify_client_id=os.getenv("SPOTIFY_CLIENT_ID", "").strip(),
        spotify_client_secret=os.getenv("SPOTIFY_CLIENT_SECRET", "").strip(),
        spotify_redirect_uri=os.getenv(
            "SPOTIFY_REDIRECT_URI", "http://127.0.0.1:8000/callback"
        ).strip(),
        spotify_demo_mode=os.getenv("SPOTIFY_DEMO_MODE", "false").lower()
        in ("1", "true", "yes"),
        spotify_token_path=token_path,
        model_path=model_path,
        confidence_threshold=float(os.getenv("GESTURE_CONFIDENCE_THRESHOLD", "0.70")),
        cooldown_seconds=float(os.getenv("GESTURE_COOLDOWN_SECONDS", "1.5")),
        swipe_threshold=float(os.getenv("SWIPE_THRESHOLD", "0.18")),
        swipe_window_ms=int(os.getenv("SWIPE_WINDOW_MS", "700")),
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8000")),
    )
