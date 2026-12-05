"""API integration tests for /health, /predict, and /control endpoints."""

import base64
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.config import Settings
from backend.main import create_app
from backend.ml.collect_data import _generate_synthetic_pose


def _make_test_client(tmp_path: Path) -> TestClient:
    settings = Settings(
        spotify_client_id="",
        spotify_client_secret="",
        spotify_redirect_uri="http://127.0.0.1:8000/callback",
        spotify_demo_mode=True,
        spotify_token_path=tmp_path / "token.json",
        model_path=tmp_path / "missing_model.joblib",
        confidence_threshold=0.70,
        cooldown_seconds=1.5,
        swipe_threshold=0.13,
        swipe_window_ms=900,
        swipe_cooldown_ms=1000,
        stable_frames=5,
        release_frames=3,
        confidence_hysteresis=0.08,
        pinch_enter_ratio=0.22,
        pinch_exit_ratio=0.34,
        min_finger_straightness=0.45,
        host="127.0.0.1",
        port=8000,
    )
    app = create_app(settings=settings)
    return TestClient(app)


def test_health_endpoint(tmp_path: Path) -> None:
    with _make_test_client(tmp_path) as client:
        res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["demo_mode"] is True


def test_predict_endpoint_returns_gesture_and_metadata(tmp_path: Path) -> None:
    with _make_test_client(tmp_path) as client:
        rng = np.random.default_rng(1)
        pose = _generate_synthetic_pose("open_palm", rng)
        landmarks = [{"x": float(p[0]), "y": float(p[1]), "z": float(p[2])} for p in pose]

        res = client.post(
            "/predict",
            json={"landmarks": landmarks, "session_id": "api-test", "timestamp_ms": 1000},
        )
    assert res.status_code == 200
    body = res.json()
    assert body["gesture"] == "open_palm"
    assert body["confidence"] > 0.7
    assert body["metadata"]["action"] == "play_pause"


def test_predict_endpoint_rejects_bad_landmark_count(tmp_path: Path) -> None:
    with _make_test_client(tmp_path) as client:
        res = client.post("/predict", json={"landmarks": [[0.1, 0.2, 0.0]]})
    assert res.status_code == 422


def test_control_endpoint_all_gestures_and_cooldown(tmp_path: Path) -> None:
    with _make_test_client(tmp_path) as client:
        # Play/pause toggle
        r1 = client.post("/control", json={"gesture": "open_palm", "force": True})
        assert r1.status_code == 200
        assert r1.json()["status"] == "executed"
        assert r1.json()["current_track"]["is_playing"] is False

        # Next track
        r2 = client.post("/control", json={"gesture": "two_fingers", "force": True})
        assert r2.status_code == 200
        assert r2.json()["current_track"]["name"] == "Midnight City"

        # Previous track via swipe_left
        r3 = client.post("/control", json={"gesture": "swipe_left", "force": True})
        assert r3.status_code == 200
        assert r3.json()["current_track"]["name"] == "Blinding Lights"

        # Like song via thumbs_up
        r4 = client.post("/control", json={"gesture": "thumbs_up", "force": True})
        assert r4.status_code == 200
        assert r4.json()["current_track"]["is_liked"] is True

        # Mute via pinch
        r5 = client.post("/control", json={"gesture": "pinch", "force": True})
        assert r5.status_code == 200
        assert r5.json()["current_track"]["is_muted"] is True

        # Non-forced call immediately after triggers cooldown
        r6 = client.post("/control", json={"gesture": "open_palm", "force": False})
        assert r6.status_code == 200
        assert r6.json()["status"] == "cooldown"


def test_gesture_map_keeps_competition_mapping(tmp_path: Path) -> None:
    with _make_test_client(tmp_path) as client:
        res = client.get("/gesture-map")
    assert res.status_code == 200
    gestures = {item["gesture"]: item["action"] for item in res.json()["gestures"]}
    assert gestures == {
        "open_palm": "play_pause",
        "thumbs_up": "like_track",
        "two_fingers": "next_track",
        "swipe_left": "previous_track",
        "pinch": "toggle_mute",
    }


def test_voice_only_actions(tmp_path: Path) -> None:
    with _make_test_client(tmp_path) as client:
        up = client.post("/control", json={"action": "volume_up", "force": True})
        assert up.json()["current_track"]["volume_percent"] == 75

        down = client.post("/control", json={"action": "volume_down", "force": True})
        assert down.json()["current_track"]["volume_percent"] == 65

        shuffle = client.post("/control", json={"action": "shuffle", "force": True})
        assert shuffle.json()["current_track"]["shuffle_state"] is True

        volume = client.post(
            "/control", json={"action": "set_volume", "value": 30, "force": True}
        )
        assert volume.json()["current_track"]["volume_percent"] == 30


def test_voice_search_and_explicit_shuffle_actions(tmp_path: Path) -> None:
    with _make_test_client(tmp_path) as client:
        track = client.post(
            "/control",
            json={"action": "play_track", "value": "levitating", "force": True},
        )
        assert track.status_code == 200
        assert track.json()["status"] == "executed"
        assert track.json()["current_track"]["name"] == "Levitating"

        artist = client.post(
            "/control",
            json={"action": "play_artist", "value": "the weeknd", "force": True},
        )
        assert artist.status_code == 200
        assert artist.json()["current_track"]["name"] == "Blinding Lights"

        missing = client.post(
            "/control",
            json={"action": "play_track", "value": "not a real song", "force": True},
        )
        assert missing.status_code == 200
        assert missing.json()["status"] == "not_found"

        bad = client.post("/control", json={"action": "play_track", "force": True})
        assert bad.status_code == 422

        off = client.post(
            "/control", json={"action": "set_shuffle", "value": False, "force": True}
        )
        assert off.json()["current_track"]["shuffle_state"] is False

        on = client.post(
            "/control", json={"action": "set_shuffle", "value": "on", "force": True}
        )
        assert on.json()["current_track"]["shuffle_state"] is True


def test_predict_frame_endpoint_handles_image(tmp_path: Path) -> None:
    with _make_test_client(tmp_path) as client:
        blank = np.zeros((120, 160, 3), dtype=np.uint8)
        ok, buf = cv2.imencode(".jpg", blank)
        assert ok
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")

        res = client.post(
            "/predict-frame",
            json={"image": f"data:image/jpeg;base64,{b64}", "session_id": "frame-test"},
        )
    assert res.status_code == 200
    body = res.json()
    assert body["hand_detected"] is False
    assert body["gesture"] == "none"
