"""FastAPI application for GestureGroove hand gesture recognition and Spotify control."""

from __future__ import annotations

import base64
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional, Union

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.config import ACTION_LABELS, BASE_DIR, GESTURE_TO_ACTION, Settings, load_settings
from backend.ml.detector import GestureClassifier, HandLandmarkDetector
from backend.spotify_client import SpotifyController

FRONTEND_DIR = BASE_DIR / "frontend"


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
        code: Optional[str] = Query(default=None),
        state: Optional[str] = Query(default=None),
        error: Optional[str] = Query(default=None),
    ) -> RedirectResponse:
        if error:
            raise HTTPException(status_code=400, detail=f"Spotify OAuth error: {error}")
        if not code:
            raise HTTPException(status_code=400, detail="Missing OAuth authorization code.")
        try:
            app.state.spotify.exchange_code(code=code, state=state)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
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
            return {
                "hand_detected": False,
                "landmarks": None,
                "handedness": None,
                "gesture": "none",
                "confidence": 0.0,
                "metadata": {
                    "model_type": app.state.classifier.model_type,
                    "using_trained_model": app.state.classifier.using_trained_model,
                    "action": None,
                    "is_confident": False,
                },
            }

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
            outcome = app.state.spotify.execute_action(resolved_action)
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
