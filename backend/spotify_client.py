"""Spotify Web API OAuth 2.0 client, playback controller, and Demo Mode simulator."""

from __future__ import annotations

import json
import secrets
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from urllib.parse import urlencode

import httpx

from backend.config import Settings

SPOTIFY_AUTH_URL = "https://accounts.spotify.com/authorize"
SPOTIFY_TOKEN_URL = "https://accounts.spotify.com/api/token"
SPOTIFY_API_BASE = "https://api.spotify.com/v1"

SPOTIFY_SCOPES = (
    "user-read-playback-state "
    "user-modify-playback-state "
    "user-read-currently-playing "
    "user-library-modify "
    "user-library-read"
)

DEMO_TRACKS: List[Dict[str, Any]] = [
    {
        "track_id": "demo-1",
        "name": "Blinding Lights",
        "artists": ["The Weeknd"],
        "album": "After Hours",
        "album_art_url": "",
        "duration_ms": 200040,
    },
    {
        "track_id": "demo-2",
        "name": "Midnight City",
        "artists": ["M83"],
        "album": "Hurry Up, We're Dreaming",
        "album_art_url": "",
        "duration_ms": 243960,
    },
    {
        "track_id": "demo-3",
        "name": "Levitating",
        "artists": ["Dua Lipa"],
        "album": "Future Nostalgia",
        "album_art_url": "",
        "duration_ms": 203064,
    },
    {
        "track_id": "demo-4",
        "name": "Starboy",
        "artists": ["The Weeknd", "Daft Punk"],
        "album": "Starboy",
        "album_art_url": "",
        "duration_ms": 230453,
    },
]


class SpotifyController:
    """Handles Spotify OAuth 2.0 tokens, Web API playback actions, and Demo Mode."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._oauth_states: set = set()
        self._token_data: Optional[Dict[str, Any]] = self._load_token(
            settings.spotify_token_path
        )
        self._previous_volume: int = 65

        # Stateful demo playback for offline/unconfigured testing
        self._demo_index: int = 0
        self._demo_playing: bool = True
        self._demo_volume: int = 65
        self._demo_shuffle: bool = False
        self._demo_liked_ids: set = set()

    @property
    def is_demo_mode(self) -> bool:
        """Return True when operating in simulated Demo Mode."""
        return self.settings.spotify_demo_mode or not self.settings.spotify_configured

    @property
    def is_authenticated(self) -> bool:
        """Return True when a Spotify OAuth token is loaded."""
        return bool(self._token_data and self._token_data.get("access_token"))

    @staticmethod
    def _coerce_bool(value: Any) -> bool:
        """Accept natural on/off values from voice commands and API clients."""
        if isinstance(value, bool):
            return value
        text = str(value).strip().lower()
        if text in ("true", "1", "on", "yes", "enable"):
            return True
        if text in ("false", "0", "off", "no", "disable"):
            return False
        return bool(value)

    def _load_token(self, path: Path) -> Optional[Dict[str, Any]]:
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def _save_token(self, token_data: Dict[str, Any]) -> None:
        self._token_data = token_data
        self.settings.spotify_token_path.write_text(
            json.dumps(token_data, indent=2), encoding="utf-8"
        )

    def clear_token(self) -> None:
        """Remove stored OAuth token."""
        self._token_data = None
        if self.settings.spotify_token_path.exists():
            self.settings.spotify_token_path.unlink()

    def create_authorize_url(self) -> str:
        """Build the Spotify OAuth 2.0 Authorization Code URL."""
        if not self.settings.spotify_configured:
            raise ValueError(
                "SPOTIFY_CLIENT_ID and SPOTIFY_CLIENT_SECRET must be configured in .env."
            )
        state = secrets.token_urlsafe(16)
        self._oauth_states.add(state)
        params = {
            "client_id": self.settings.spotify_client_id,
            "response_type": "code",
            "redirect_uri": self.settings.spotify_redirect_uri,
            "scope": SPOTIFY_SCOPES,
            "state": state,
            "show_dialog": "true",
        }
        return f"{SPOTIFY_AUTH_URL}?{urlencode(params)}"

    def exchange_code(self, code: str, state: Optional[str] = None) -> Dict[str, Any]:
        """Exchange an OAuth authorization code for access and refresh tokens."""
        if state is not None and state not in self._oauth_states:
            raise ValueError("Invalid OAuth state parameter.")
        if state is not None:
            self._oauth_states.discard(state)

        with httpx.Client(timeout=10.0) as client:
            resp = client.post(
                SPOTIFY_TOKEN_URL,
                data={
                    "grant_type": "authorization_code",
                    "code": code,
                    "redirect_uri": self.settings.spotify_redirect_uri,
                },
                auth=(
                    self.settings.spotify_client_id,
                    self.settings.spotify_client_secret,
                ),
            )
        if resp.status_code != 200:
            raise RuntimeError(f"Spotify token exchange failed: {resp.text}")

        data = resp.json()
        data["expires_at"] = time.time() + int(data.get("expires_in", 3600)) - 30
        self._save_token(data)
        return data

    def _ensure_access_token(self) -> str:
        if not self._token_data:
            raise PermissionError("Spotify account is not authenticated.")

        expires_at = float(self._token_data.get("expires_at", 0))
        if time.time() < expires_at and self._token_data.get("access_token"):
            return str(self._token_data["access_token"])

        refresh_token = self._token_data.get("refresh_token")
        if not refresh_token:
            raise PermissionError("Spotify token expired and no refresh token is available.")

        with httpx.Client(timeout=10.0) as client:
            resp = client.post(
                SPOTIFY_TOKEN_URL,
                data={
                    "grant_type": "refresh_token",
                    "refresh_token": refresh_token,
                },
                auth=(
                    self.settings.spotify_client_id,
                    self.settings.spotify_client_secret,
                ),
            )
        if resp.status_code != 200:
            raise PermissionError(f"Spotify token refresh failed: {resp.text}")

        refreshed = resp.json()
        refreshed["refresh_token"] = refreshed.get("refresh_token", refresh_token)
        refreshed["expires_at"] = time.time() + int(refreshed.get("expires_in", 3600)) - 30
        self._save_token(refreshed)
        return str(refreshed["access_token"])

    def _api_request(
        self,
        method: str,
        endpoint: str,
        params: Optional[Dict[str, Any]] = None,
        json_body: Optional[Dict[str, Any]] = None,
    ) -> httpx.Response:
        token = self._ensure_access_token()
        headers = {"Authorization": f"Bearer {token}"}
        with httpx.Client(timeout=10.0) as client:
            return client.request(
                method,
                f"{SPOTIFY_API_BASE}{endpoint}",
                headers=headers,
                params=params,
                json=json_body,
            )

    def _demo_current_track(self) -> Dict[str, Any]:
        track = DEMO_TRACKS[self._demo_index % len(DEMO_TRACKS)]
        return {
            "is_playing": self._demo_playing,
            "track_id": track["track_id"],
            "name": track["name"],
            "artists": track["artists"],
            "album": track["album"],
            "album_art_url": track["album_art_url"],
            "duration_ms": track["duration_ms"],
            "progress_ms": 42000,
            "volume_percent": self._demo_volume,
            "is_muted": self._demo_volume == 0,
            "shuffle_state": self._demo_shuffle,
            "is_liked": track["track_id"] in self._demo_liked_ids,
            "device_name": "GestureGroove Demo Player",
            "supports_volume": True,
            "demo_mode": True,
        }

    def get_current_track(self) -> Dict[str, Any]:
        """Return currently playing Spotify track and device playback state."""
        if self.is_demo_mode:
            return self._demo_current_track()

        if not self.is_authenticated:
            return {
                "is_playing": False,
                "track_id": None,
                "name": "Connect Spotify to view playback",
                "artists": [],
                "album": "",
                "album_art_url": "",
                "duration_ms": 0,
                "progress_ms": 0,
                "volume_percent": None,
                "is_muted": False,
                "shuffle_state": False,
                "is_liked": False,
                "device_name": None,
                "supports_volume": False,
                "demo_mode": False,
                "authenticated": False,
            }

        resp = self._api_request("GET", "/me/player")
        if resp.status_code == 204 or not resp.content:
            return {
                "is_playing": False,
                "track_id": None,
                "name": "No active Spotify playback",
                "artists": [],
                "album": "",
                "album_art_url": "",
                "duration_ms": 0,
                "progress_ms": 0,
                "volume_percent": None,
                "is_muted": False,
                "shuffle_state": False,
                "is_liked": False,
                "device_name": None,
                "supports_volume": False,
                "demo_mode": False,
                "authenticated": True,
            }

        if resp.status_code >= 400:
            raise RuntimeError(f"Spotify API error ({resp.status_code}): {resp.text}")

        data = resp.json()
        item = data.get("item") or {}
        device = data.get("device") or {}
        images = (item.get("album") or {}).get("images") or []
        volume = device.get("volume_percent")
        track_id = item.get("id")

        is_liked = False
        if track_id:
            liked_resp = self._api_request(
                "GET",
                "/me/library/contains",
                params={"uris": f"spotify:track:{track_id}"},
            )
            if liked_resp.status_code >= 400:
                liked_resp = self._api_request(
                    "GET", "/me/tracks/contains", params={"ids": track_id}
                )
            if liked_resp.status_code == 200:
                flags = liked_resp.json()
                is_liked = bool(flags and flags[0])

        return {
            "is_playing": bool(data.get("is_playing", False)),
            "track_id": track_id,
            "name": item.get("name") or "Unknown Track",
            "artists": [a.get("name", "") for a in item.get("artists", [])],
            "album": (item.get("album") or {}).get("name", ""),
            "album_art_url": images[0]["url"] if images else "",
            "duration_ms": int(item.get("duration_ms") or 0),
            "progress_ms": int(data.get("progress_ms") or 0),
            "volume_percent": volume,
            "is_muted": volume == 0 if volume is not None else False,
            "shuffle_state": bool(data.get("shuffle_state", False)),
            "is_liked": is_liked,
            "device_name": device.get("name"),
            "supports_volume": bool(device.get("supports_volume", True)),
            "demo_mode": False,
            "authenticated": True,
        }

    def execute_action(
        self, action: str, value: Optional[Union[int, str, bool]] = None
    ) -> Dict[str, Any]:
        """Execute a mapped Spotify playback action and return status + track state."""
        if self.is_demo_mode:
            return self._execute_demo_action(action, value=value)

        if not self.is_authenticated:
            return {
                "status": "auth_required",
                "message": "Connect your Spotify account via /auth/login first.",
                "current_track": self.get_current_track(),
            }

        current = self.get_current_track()

        if action == "play_pause":
            endpoint = "/me/player/pause" if current["is_playing"] else "/me/player/play"
            resp = self._api_request("PUT", endpoint)
            msg = "Paused playback." if current["is_playing"] else "Resumed playback."
        elif action == "like_track":
            track_id = current.get("track_id")
            if not track_id:
                return {
                    "status": "no_track",
                    "message": "No active track to like.",
                    "current_track": current,
                }
            resp = self._api_request(
                "PUT", "/me/library", params={"uris": f"spotify:track:{track_id}"}
            )
            if resp.status_code >= 400:
                # Older apps with extended quota still use the legacy endpoint.
                legacy = self._api_request(
                    "PUT", "/me/tracks", params={"ids": track_id}
                )
                if legacy.status_code < 400:
                    resp = legacy
            msg = f"Saved '{current['name']}' to Liked Songs."
        elif action == "next_track":
            resp = self._api_request("POST", "/me/player/next")
            msg = "Skipped to next track."
        elif action == "previous_track":
            resp = self._api_request("POST", "/me/player/previous")
            msg = "Skipped to previous track."
        elif action == "toggle_mute":
            if not current.get("supports_volume"):
                return {
                    "status": "unsupported",
                    "message": "Active Spotify device does not support volume control.",
                    "current_track": current,
                }
            vol = current.get("volume_percent")
            if vol is None:
                return {
                    "status": "no_device",
                    "message": "No active Spotify device found for mute/unmute.",
                    "current_track": current,
                }
            if vol > 0:
                self._previous_volume = int(vol)
                target_vol = 0
                msg = "Muted playback."
            else:
                target_vol = self._previous_volume or 50
                msg = f"Unmuted playback (volume {target_vol}%)."
            resp = self._api_request(
                "PUT", "/me/player/volume", params={"volume_percent": target_vol}
            )
        elif action in ("volume_up", "volume_down", "set_volume"):
            if not current.get("supports_volume"):
                return {
                    "status": "unsupported",
                    "message": "Active Spotify device does not support volume control.",
                    "current_track": current,
                }
            vol = current.get("volume_percent")
            if vol is None:
                return {
                    "status": "no_device",
                    "message": "No active Spotify device found for volume control.",
                    "current_track": current,
                }
            if action == "set_volume":
                target_vol = max(0, min(100, int(value if value is not None else vol)))
            else:
                step = 10 if action == "volume_up" else -10
                target_vol = max(0, min(100, int(vol) + step))
            if target_vol > 0:
                self._previous_volume = target_vol
            resp = self._api_request(
                "PUT", "/me/player/volume", params={"volume_percent": target_vol}
            )
            msg = f"Volume set to {target_vol}%."
        elif action == "shuffle":
            new_state = not bool(current.get("shuffle_state"))
            resp = self._api_request(
                "PUT", "/me/player/shuffle", params={"state": str(new_state).lower()}
            )
            msg = "Shuffle on." if new_state else "Shuffle off."
        elif action == "set_shuffle":
            new_state = self._coerce_bool(value)
            resp = self._api_request(
                "PUT", "/me/player/shuffle", params={"state": str(new_state).lower()}
            )
            msg = "Shuffle on." if new_state else "Shuffle off."
        elif action in ("play_track", "play_artist"):
            query = str(value or "").strip()
            if not query:
                return {
                    "status": "no_query",
                    "message": "Say a song or artist name after 'play'.",
                    "current_track": current,
                }
            kind = "track" if action == "play_track" else "artist"
            search = self._api_request(
                "GET", "/search", params={"q": query, "type": kind, "limit": 1}
            )
            if search.status_code >= 400:
                return {
                    "status": "error",
                    "message": f"Spotify search failed ({search.status_code}).",
                    "current_track": current,
                }
            items = (search.json().get(f"{kind}s") or {}).get("items") or []
            played_kind = kind

            # "Play <name>" is ambiguous. If no track matches, fall back to an
            # artist context so a spoken artist name still does something useful.
            if not items and kind == "track":
                search = self._api_request(
                    "GET", "/search", params={"q": query, "type": "artist", "limit": 1}
                )
                if search.status_code < 400:
                    items = (search.json().get("artists") or {}).get("items") or []
                    played_kind = "artist"

            if not items:
                return {
                    "status": "not_found",
                    "message": f"No song or artist found for '{query}'.",
                    "current_track": current,
                }
            found = items[0]
            payload = (
                {"context_uri": found["uri"]}
                if played_kind == "artist"
                else {"uris": [found["uri"]]}
            )
            resp = self._api_request("PUT", "/me/player/play", json_body=payload)
            name = found.get("name", query)
            msg = f"Playing {played_kind} '{name}'."
        else:
            raise ValueError(f"Unsupported Spotify action: {action}")

        if resp.status_code >= 400:
            return {
                "status": "error",
                "message": f"Spotify API returned {resp.status_code}: {resp.text}",
                "current_track": current,
            }

        updated_track = self.get_current_track()
        return {
            "status": "executed",
            "message": msg,
            "current_track": updated_track,
        }

    def _execute_demo_action(
        self, action: str, value: Optional[Union[int, str, bool]] = None
    ) -> Dict[str, Any]:
        if action == "play_pause":
            self._demo_playing = not self._demo_playing
            msg = "Demo: Resumed playback." if self._demo_playing else "Demo: Paused playback."
        elif action == "like_track":
            track_id = DEMO_TRACKS[self._demo_index]["track_id"]
            self._demo_liked_ids.add(track_id)
            msg = f"Demo: Liked '{DEMO_TRACKS[self._demo_index]['name']}'."
        elif action == "next_track":
            self._demo_index = (self._demo_index + 1) % len(DEMO_TRACKS)
            self._demo_playing = True
            msg = f"Demo: Skipped to '{DEMO_TRACKS[self._demo_index]['name']}'."
        elif action == "previous_track":
            self._demo_index = (self._demo_index - 1) % len(DEMO_TRACKS)
            self._demo_playing = True
            msg = f"Demo: Back to '{DEMO_TRACKS[self._demo_index]['name']}'."
        elif action == "toggle_mute":
            if self._demo_volume > 0:
                self._previous_volume = self._demo_volume
                self._demo_volume = 0
                msg = "Demo: Muted playback."
            else:
                self._demo_volume = self._previous_volume or 65
                msg = f"Demo: Unmuted playback ({self._demo_volume}%)."
        elif action in ("volume_up", "volume_down", "set_volume"):
            if action == "set_volume":
                self._demo_volume = max(0, min(100, int(value if value is not None else 65)))
            else:
                step = 10 if action == "volume_up" else -10
                self._demo_volume = max(0, min(100, self._demo_volume + step))
            if self._demo_volume > 0:
                self._previous_volume = self._demo_volume
            msg = f"Demo: Volume set to {self._demo_volume}%."
        elif action == "shuffle":
            self._demo_shuffle = not self._demo_shuffle
            msg = "Demo: Shuffle on." if self._demo_shuffle else "Demo: Shuffle off."
        elif action == "set_shuffle":
            self._demo_shuffle = self._coerce_bool(value)
            msg = "Demo: Shuffle on." if self._demo_shuffle else "Demo: Shuffle off."
        elif action in ("play_track", "play_artist"):
            query = str(value or "").strip().lower()
            if not query:
                return {
                    "status": "no_query",
                    "message": "Say a song or artist name after 'play'.",
                    "current_track": self._demo_current_track(),
                }
            match = next(
                (
                    (index, track)
                    for index, track in enumerate(DEMO_TRACKS)
                    if query in track["name"].lower()
                    or any(query in artist.lower() for artist in track["artists"])
                ),
                None,
            )
            if match is None:
                return {
                    "status": "not_found",
                    "message": f"Demo: no song or artist found for '{query}'.",
                    "current_track": self._demo_current_track(),
                }
            self._demo_index, track = match
            self._demo_playing = True
            msg = f"Demo: Playing '{track['name']}' by {', '.join(track['artists'])}."
        else:
            raise ValueError(f"Unsupported Spotify action: {action}")

        return {
            "status": "executed",
            "message": msg,
            "current_track": self._demo_current_track(),
        }
