const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
];

const ACTION_TEXT = {
  play_pause: "Play / Pause",
  like_track: "Like Song",
  next_track: "Next Track",
  previous_track: "Previous Track",
  toggle_mute: "Mute / Unmute",
};

const els = {
  video: document.getElementById("webcam"),
  canvas: document.getElementById("overlay"),
  placeholder: document.getElementById("camera-placeholder"),
  toggleCamBtn: document.getElementById("toggle-camera-btn"),
  autoTrigger: document.getElementById("auto-trigger-toggle"),
  gestureName: document.getElementById("gesture-name"),
  gestureAction: document.getElementById("gesture-action"),
  confidenceText: document.getElementById("confidence-text"),
  confidenceBar: document.getElementById("confidence-bar"),
  modelBadge: document.getElementById("model-badge"),
  spotifyBadge: document.getElementById("spotify-badge"),
  connectBtn: document.getElementById("connect-spotify-btn"),
  logoutBtn: document.getElementById("logout-spotify-btn"),
  albumArt: document.getElementById("album-art"),
  albumPlaceholder: document.getElementById("album-placeholder"),
  trackTitle: document.getElementById("track-title"),
  trackArtist: document.getElementById("track-artist"),
  trackAlbum: document.getElementById("track-album"),
  deviceName: document.getElementById("device-name"),
  playbackPill: document.getElementById("playback-state-pill"),
  volumePill: document.getElementById("volume-pill"),
  likedPill: document.getElementById("liked-pill"),
  activityLog: document.getElementById("activity-log"),
};

const captureCanvas = document.createElement("canvas");
const captureCtx = captureCanvas.getContext("2d");
const overlayCtx = els.canvas.getContext("2d");

let stream = null;
let running = false;
let inFlight = false;
let lastTriggerTime = 0;

function logEvent(text) {
  const li = document.createElement("li");
  const stamp = new Date().toLocaleTimeString();
  li.textContent = `[${stamp}] ${text}`;
  els.activityLog.prepend(li);
  while (els.activityLog.children.length > 20) {
    els.activityLog.removeChild(els.activityLog.lastChild);
  }
}

function renderTrack(track) {
  if (!track) return;
  els.trackTitle.textContent = track.name || "No active track";
  els.trackArtist.textContent = (track.artists || []).join(", ") || "—";
  els.trackAlbum.textContent = track.album || "";
  els.deviceName.textContent = track.device_name || "No device";

  if (track.album_art_url) {
    els.albumArt.src = track.album_art_url;
    els.albumArt.classList.remove("hidden");
    els.albumPlaceholder.classList.add("hidden");
  } else {
    els.albumArt.classList.add("hidden");
    els.albumPlaceholder.classList.remove("hidden");
  }

  els.playbackPill.textContent = track.is_playing ? "Playing" : "Paused";
  els.playbackPill.className = `pill ${track.is_playing ? "pill-green" : "pill-muted"}`;

  if (track.volume_percent === null || track.volume_percent === undefined) {
    els.volumePill.textContent = "Vol: —";
  } else if (track.is_muted || track.volume_percent === 0) {
    els.volumePill.textContent = "Muted (0%)";
  } else {
    els.volumePill.textContent = `Vol: ${track.volume_percent}%`;
  }

  els.likedPill.classList.toggle("hidden", !track.is_liked);
}

async function refreshHealthAndTrack() {
  try {
    const [healthRes, trackRes] = await Promise.all([
      fetch("/health"),
      fetch("/spotify/current"),
    ]);
    if (healthRes.ok) {
      const h = await healthRes.json();
      els.modelBadge.textContent = h.using_trained_model
        ? `ML: ${h.model_type}`
        : `Model: ${h.model_type}`;
      els.modelBadge.className = `pill ${h.using_trained_model ? "pill-green" : "pill-amber"}`;

      if (h.demo_mode) {
        els.spotifyBadge.textContent = "Spotify: Demo Mode";
        els.spotifyBadge.className = "pill pill-amber";
        els.connectBtn.classList.toggle("hidden", !h.spotify_configured);
        els.logoutBtn.classList.add("hidden");
      } else if (h.spotify_authenticated) {
        els.spotifyBadge.textContent = "Spotify: Connected";
        els.spotifyBadge.className = "pill pill-green";
        els.connectBtn.classList.add("hidden");
        els.logoutBtn.classList.remove("hidden");
      } else {
        els.spotifyBadge.textContent = "Spotify: Not Connected";
        els.spotifyBadge.className = "pill pill-muted";
        els.connectBtn.classList.toggle("hidden", !h.spotify_configured);
        els.logoutBtn.classList.add("hidden");
      }
    }
    if (trackRes.ok) {
      const data = await trackRes.json();
      renderTrack(data.current_track);
    }
  } catch (err) {
    logEvent(`Status check failed: ${err.message}`);
  }
}

async function sendControl(gesture, action, force = false) {
  try {
    const res = await fetch("/control", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ gesture, action, force }),
    });
    const data = await res.json();
    if (!res.ok) {
      logEvent(`Control error: ${data.detail || res.statusText}`);
      return;
    }
    renderTrack(data.current_track);
    logEvent(`${data.status.toUpperCase()}: ${data.message}`);
  } catch (err) {
    logEvent(`Control request failed: ${err.message}`);
  }
}

function drawLandmarks(landmarks) {
  const w = els.canvas.width;
  const h = els.canvas.height;
  overlayCtx.clearRect(0, 0, w, h);
  if (!landmarks || landmarks.length !== 21) return;

  overlayCtx.strokeStyle = "#1db954";
  overlayCtx.lineWidth = 2.5;
  for (const [i, j] of HAND_CONNECTIONS) {
    const a = landmarks[i];
    const b = landmarks[j];
    overlayCtx.beginPath();
    overlayCtx.moveTo(a.x * w, a.y * h);
    overlayCtx.lineTo(b.x * w, b.y * h);
    overlayCtx.stroke();
  }

  overlayCtx.fillStyle = "#f3f6fb";
  for (const pt of landmarks) {
    overlayCtx.beginPath();
    overlayCtx.arc(pt.x * w, pt.y * h, 4, 0, Math.PI * 2);
    overlayCtx.fill();
  }
}

async function processFrameLoop() {
  if (!running) return;
  if (!inFlight && els.video.readyState >= 2) {
    inFlight = true;
    try {
      const vw = els.video.videoWidth || 640;
      const vh = els.video.videoHeight || 480;
      if (els.canvas.width !== vw || els.canvas.height !== vh) {
        els.canvas.width = vw;
        els.canvas.height = vh;
      }

      // Mirror webcam frame horizontally before sending to MediaPipe
      captureCanvas.width = 480;
      captureCanvas.height = Math.round((480 * vh) / vw);
      captureCtx.save();
      captureCtx.scale(-1, 1);
      captureCtx.drawImage(
        els.video,
        -captureCanvas.width,
        0,
        captureCanvas.width,
        captureCanvas.height
      );
      captureCtx.restore();

      // Mirror video element visually to match
      els.video.style.transform = "scaleX(-1)";

      const image = captureCanvas.toDataURL("image/jpeg", 0.72);
      const res = await fetch("/predict-frame", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          image,
          session_id: "browser-webcam",
          timestamp_ms: Date.now(),
        }),
      });

      if (res.ok) {
        const pred = await res.json();
        drawLandmarks(pred.landmarks);
        const pct = Math.round((pred.confidence || 0) * 100);
        els.gestureName.textContent = pred.hand_detected ? pred.gesture : "No hand";
        const action = pred.metadata && pred.metadata.action;
        els.gestureAction.textContent = action ? (ACTION_TEXT[action] || action) : "—";
        els.confidenceText.textContent = `${pct}%`;
        els.confidenceBar.style.width = `${pct}%`;

        const now = Date.now();
        if (
          els.autoTrigger.checked &&
          pred.hand_detected &&
          pred.metadata &&
          pred.metadata.is_confident &&
          action &&
          now - lastTriggerTime > 1500
        ) {
          lastTriggerTime = now;
          await sendControl(pred.gesture, action, false);
        }
      }
    } catch (err) {
      logEvent(`Frame error: ${err.message}`);
    } finally {
      inFlight = false;
    }
  }
  setTimeout(() => requestAnimationFrame(processFrameLoop), 120);
}

async function startCamera() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false,
    });
    els.video.srcObject = stream;
    els.placeholder.classList.add("hidden");
    running = true;
    els.toggleCamBtn.textContent = "Stop Webcam";
    logEvent("Webcam started.");
    processFrameLoop();
  } catch (err) {
    logEvent(`Camera access error: ${err.message}`);
  }
}

function stopCamera() {
  running = false;
  if (stream) {
    stream.getTracks().forEach((t) => t.stop());
    stream = null;
  }
  els.video.srcObject = null;
  overlayCtx.clearRect(0, 0, els.canvas.width, els.canvas.height);
  els.placeholder.classList.remove("hidden");
  els.toggleCamBtn.textContent = "Start Webcam";
  logEvent("Webcam stopped.");
}

els.toggleCamBtn.addEventListener("click", () => {
  if (running) stopCamera();
  else startCamera();
});

document.querySelectorAll("[data-action]").forEach((btn) => {
  btn.addEventListener("click", () => {
    sendControl(btn.dataset.gesture, btn.dataset.action, true);
  });
});

els.logoutBtn.addEventListener("click", async () => {
  await fetch("/auth/logout", { method: "POST" });
  logEvent("Disconnected Spotify token.");
  refreshHealthAndTrack();
});

refreshHealthAndTrack();
setInterval(refreshHealthAndTrack, 5000);
