"""FastAPI application for GestureGroove hand gesture recognition and Spotify control."""

from __future__ import annotations

import base64
import html
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional, Union

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.config import (
    ACTION_LABELS,
    BASE_DIR,
    GESTURE_HELP,
    GESTURE_TO_ACTION,
    Settings,
    load_settings,
)
from backend.landmarks import landmark_quality, parse_landmarks
from backend.ml.detector import GestureClassifier, HandLandmarkDetector
from backend.spotify_client import SpotifyController

FRONTEND_DIR = BASE_DIR / "frontend"
logger = logging.getLogger("gesturegroove.auth")


def _no_hand_response(
    classifier: GestureClassifier, reason: str, quality: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Return a consistent 'no usable hand' frame response."""
    return {
        "hand_detected": False,
        "landmarks": None,
        "handedness": None,
        "gesture": "none",
        "confidence": 0.0,
        "metadata": {
            "model_type": classifier.model_type,
            "using_trained_model": classifier.using_trained_model,
            "action": None,
            "is_confident": False,
            "hand_reason": reason,
            "hand_quality": quality or {},
        },
    }


def oauth_error_page(title: str, detail: str) -> HTMLResponse:
    """Render a readable OAuth failure with an obvious retry action."""
    return HTMLResponse(
        f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{title} · GestureGroove</title>
<style>
 body{{margin:0;min-height:100vh;display:grid;place-items:center;background:#0a0d12;color:#f4f7fb;
 font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
 .box{{max-width:520px;padding:32px;border:1px solid #273344;border-radius:18px;background:#121821}}
 h1{{margin:0 0 12px;font-size:1.3rem}} p{{color:#93a1b8;line-height:1.6}}
 code{{background:#1d2735;padding:2px 6px;border-radius:5px;color:#ffdda0}}
 a{{display:inline-block;margin-top:14px;padding:10px 18px;border-radius:999px;
 background:#1db954;color:#06170d;text-decoration:none;font-weight:700}}
</style></head><body><div class="box"><h1>{title}</h1><p>{detail}</p>
<a href="/auth/login">Try connecting again</a> · <a href="/">Back to app</a></div></body></html>"""
    )


class LandmarkPoint(BaseModel):
    x: float
    y: float
    z: float = 0.0


class PredictRequest(BaseModel):
    landmarks: List[Union[LandmarkPoint, List[float]]]
    session_id: str = "default"
    timestamp_ms: Optional[int] = None


class PredictResponse(BaseModel):
    gesture: str
    confidence: float
    metadata: Dict[str, Any] = Field(default_factory=dict)


class PredictFrameRequest(BaseModel):
    image: str
    session_id: str = "browser"
    timestamp_ms: Optional[int] = None


class ControlRequest(BaseModel):
    gesture: Optional[str] = None
    action: Optional[str] = None
    force: bool = False
    value: Optional[Union[int, str]] = None


class ControlResponse(BaseModel):
    status: str
    action: Optional[str] = None
    gesture: Optional[str] = None
    message: str
    current_track: Dict[str, Any]


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    """Create and configure the GestureGroove FastAPI application."""
    cfg = settings or load_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        yield
        if application.state.detector is not None:
            application.state.detector.close()
            application.state.detector = None

    app = FastAPI(
        title="GestureGroove API",
        description="Real-time MediaPipe + ML hand gesture recognition for Spotify control.",
        version="0.1.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    classifier = GestureClassifier(
        model_path=cfg.model_path,
        confidence_threshold=cfg.confidence_threshold,
        swipe_threshold=cfg.swipe_threshold,
        swipe_window_ms=cfg.swipe_window_ms,
        swipe_cooldown_ms=cfg.swipe_cooldown_ms,
        stable_frames=cfg.stable_frames,
        release_frames=cfg.release_frames,
        hysteresis=cfg.confidence_hysteresis,
        pinch_enter_ratio=cfg.pinch_enter_ratio,
        pinch_exit_ratio=cfg.pinch_exit_ratio,
        min_finger_straightness=cfg.min_finger_straightness,
    )
    spotify = SpotifyController(cfg)

    app.state.settings = cfg
    app.state.classifier = classifier
    app.state.spotify = spotify
    app.state.detector = None
    app.state.last_control_at = 0.0

    def get_detector() -> HandLandmarkDetector:
        if app.state.detector is None:
            app.state.detector = HandLandmarkDetector()
        return app.state.detector

    if FRONTEND_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/")
    def index() -> FileResponse:
        index_path = FRONTEND_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Frontend index.html not found.")
        return FileResponse(str(index_path))

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "model_type": app.state.classifier.model_type,
            "using_trained_model": app.state.classifier.using_trained_model,
            "spotify_configured": cfg.spotify_configured,
            "spotify_authenticated": app.state.spotify.is_authenticated,
            "demo_mode": app.state.spotify.is_demo_mode,
        }

    @app.get("/gesture-map")
    def gesture_map() -> Dict[str, Any]:
        """Single source of truth for the UI gesture guide and voice commands."""
        return {
            "gestures": [
                {
                    "gesture": gesture,
                    "action": action,
                    "label": ACTION_LABELS[action],
                    "help": GESTURE_HELP.get(gesture, ""),
                }
                for gesture, action in GESTURE_TO_ACTION.items()
            ],
            "actions": ACTION_LABELS,
            "stability": {
                "stable_frames": cfg.stable_frames,
                "release_frames": cfg.release_frames,
                "confidence_threshold": cfg.confidence_threshold,
                "pinch_enter_ratio": cfg.pinch_enter_ratio,
            },
        }

    @app.get("/auth/status")
    def auth_status() -> Dict[str, Any]:
        return {
            "configured": cfg.spotify_configured,
            "authenticated": app.state.spotify.is_authenticated,
            "demo_mode": app.state.spotify.is_demo_mode,
            "redirect_uri": cfg.spotify_redirect_uri,
        }

    @app.get("/auth/login")
    def auth_login() -> RedirectResponse:
        try:
            url = app.state.spotify.create_authorize_url()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return RedirectResponse(url=url)

    @app.get("/callback")
    def auth_callback(
        request: Request,
        code: Optional[str] = Query(default=None),
        state: Optional[str] = Query(default=None),
        error: Optional[str] = Query(default=None),
        error_description: Optional[str] = Query(default=None),
    ) -> Response:
        raw_url = str(request.url)
        logger.info(
            "OAuth callback received: %s",
            raw_url.replace(code or "__none__", "<redacted>") if code else raw_url,
        )
        if error:
            detail = f"Spotify rejected the authorization: <code>{html.escape(error)}</code>."
            if error_description:
                detail += f" {html.escape(error_description)}."
            return oauth_error_page("Connection denied", detail)
        if not code:
            return oauth_error_page(
                "No authorization code",
                "Spotify opened the callback without an authorization code. "
                "This usually means the login was cancelled or the browser dropped the "
                "query string. Make sure the redirect URI registered in your Spotify "
                f"dashboard is exactly <code>{html.escape(cfg.spotify_redirect_uri)}</code>, "
                "then try again from the app's Connect Spotify button.",
            )
        try:
            app.state.spotify.exchange_code(code=code, state=state)
        except Exception as exc:
            logger.warning("OAuth token exchange failed: %s", exc)
            return oauth_error_page(
                "Could not finish connecting",
                f"Spotify rejected the code exchange: <code>{html.escape(str(exc))}</code>. "
                "Try connecting again; if it keeps failing, confirm the client ID and "
                "secret belong to the same Spotify app as the redirect URI.",
            )
        return RedirectResponse(url="/")

    @app.post("/auth/logout")
    def auth_logout() -> Dict[str, str]:
        app.state.spotify.clear_token()
        return {"status": "logged_out"}

    @app.get("/spotify/current")
    def spotify_current() -> Dict[str, Any]:
        try:
            track = app.state.spotify.get_current_track()
        except PermissionError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return {"current_track": track}

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> PredictResponse:
        try:
            result = app.state.classifier.predict(
                raw_landmarks=req.landmarks,
                session_id=req.session_id,
                timestamp_ms=req.timestamp_ms,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return PredictResponse(**result)

    @app.post("/predict-frame")
    def predict_frame(req: PredictFrameRequest) -> Dict[str, Any]:
        try:
            import cv2
        except ImportError as exc:
            raise HTTPException(
                status_code=500, detail="OpenCV is required for /predict-frame."
            ) from exc

        encoded = req.image.split(",", 1)[-1]
        try:
            raw_bytes = base64.b64decode(encoded)
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid base64 image payload.") from exc

        np_buf = np.frombuffer(raw_bytes, dtype=np.uint8)
        frame = cv2.imdecode(np_buf, cv2.IMREAD_COLOR)
        if frame is None:
            raise HTTPException(status_code=400, detail="Could not decode image frame.")

        try:
            detector = get_detector()
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        landmarks, handedness = detector.extract_from_bgr(frame, draw=False)
        if landmarks is None:
            return _no_hand_response(app.state.classifier, "no_hand")
        # MediaPipe can report a hand from noise or a clipped edge of the frame.
        # Those poses must never be allowed to become an open-palm trigger.
        quality = landmark_quality(parse_landmarks(landmarks))
        if not quality["valid"]:
            return _no_hand_response(app.state.classifier, "low_quality", quality)

        prediction = app.state.classifier.predict(
            raw_landmarks=landmarks,
            session_id=req.session_id,
            timestamp_ms=req.timestamp_ms,
        )
        return {
            "hand_detected": True,
            "landmarks": landmarks,
            "handedness": handedness,
            **prediction,
        }

    @app.post("/control", response_model=ControlResponse)
    def control(req: ControlRequest) -> ControlResponse:
        resolved_action = req.action or (
            GESTURE_TO_ACTION.get(req.gesture) if req.gesture else None
        )
        if not resolved_action:
            raise HTTPException(
                status_code=400,
                detail="Provide a valid 'action' or mapped 'gesture'.",
            )
        if resolved_action not in ACTION_LABELS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported action '{resolved_action}'.",
            )

        value = req.value
        if resolved_action == "set_volume":
            try:
                volume = int(str(value))
            except (TypeError, ValueError) as exc:
                raise HTTPException(
                    status_code=422, detail="set_volume requires a number from 0 to 100."
                ) from exc
            if not 0 <= volume <= 100:
                raise HTTPException(
                    status_code=422, detail="set_volume requires a number from 0 to 100."
                )
            value = volume
        elif resolved_action in ("play_track", "play_artist"):
            if not isinstance(value, str) or not value.strip():
                raise HTTPException(
                    status_code=422,
                    detail=f"{resolved_action} requires a song or artist name.",
                )
            value = value.strip()

        now = time.monotonic()
        if not req.force and (now - app.state.last_control_at) < cfg.cooldown_seconds:
            remaining = round(cfg.cooldown_seconds - (now - app.state.last_control_at), 2)
            return ControlResponse(
                status="cooldown",
                action=resolved_action,
                gesture=req.gesture,
                message=f"Cooldown active ({remaining}s remaining).",
                current_track=app.state.spotify.get_current_track(),
            )

        app.state.last_control_at = now
        try:
            outcome = app.state.spotify.execute_action(resolved_action, value=value)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        return ControlResponse(
            status=outcome["status"],
            action=resolved_action,
            gesture=req.gesture,
            message=outcome["message"],
            current_track=outcome["current_track"],
        )

    return app


app = create_app()
