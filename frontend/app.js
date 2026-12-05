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
  volume_up: "Volume Up",
  volume_down: "Volume Down",
  set_volume: "Set Volume",
  shuffle: "Toggle Shuffle",
  set_shuffle: "Shuffle On / Off",
  play_track: "Play Song",
  play_artist: "Play Artist",
};

const GESTURE_META = {
  open_palm: { icon: "✋", label: "Open Palm" },
  thumbs_up: { icon: "👍", label: "Thumbs Up" },
  two_fingers: { icon: "✌️", label: "Two Fingers" },
  swipe_left: { icon: "⬅️", label: "Swipe Left" },
  pinch: { icon: "🤏", label: "Pinch" },
  neutral: { icon: "✊", label: "Neutral" },
};

const els = {
  video: document.getElementById("webcam"),
  canvas: document.getElementById("overlay"),
  stageHud: document.getElementById("stage-hud"),
  fpsChip: document.getElementById("fps-chip"),
  gestureHud: document.getElementById("gesture-hud"),
  lockRing: document.getElementById("lock-ring"),
  lockPercent: document.getElementById("lock-percent"),
  gestureName: document.getElementById("gesture-name"),
  gestureHint: document.getElementById("gesture-hint"),
  stageFooter: document.getElementById("stage-footer"),
  lockStatus: document.getElementById("lock-status"),
  pinchReadout: document.getElementById("pinch-readout"),
  placeholder: document.getElementById("camera-placeholder"),
  toggleCamBtn: document.getElementById("toggle-camera-btn"),
  placeholderStartBtn: document.getElementById("placeholder-start-btn"),
  autoTrigger: document.getElementById("auto-trigger-toggle"),
  gestureValue: document.getElementById("gesture-value"),
  gestureAction: document.getElementById("gesture-action"),
  confidenceText: document.getElementById("confidence-text"),
  confidenceBar: document.getElementById("confidence-bar"),
  stabilityText: document.getElementById("stability-text"),
  thresholdText: document.getElementById("threshold-text"),
  modelBadge: document.getElementById("model-badge"),
  spotifyBadge: document.getElementById("spotify-badge"),
  spotifySetupHint: document.getElementById("spotify-setup-hint"),
  connectBtn: document.getElementById("connect-spotify-btn"),
  logoutBtn: document.getElementById("logout-spotify-btn"),
  albumArt: document.getElementById("album-art"),
  albumPlaceholder: document.getElementById("album-placeholder"),
  trackTitle: document.getElementById("track-title"),
  trackArtist: document.getElementById("track-artist"),
  trackAlbum: document.getElementById("track-album"),
  deviceName: document.getElementById("device-name"),
  playbackPill: document.getElementById("playback-state-pill"),
  likedPill: document.getElementById("liked-pill"),
  shufflePill: document.getElementById("shuffle-pill"),
  likeBtn: document.getElementById("like-btn"),
  muteBtn: document.getElementById("mute-btn"),
  shuffleBtn: document.getElementById("shuffle-btn"),
  playIcon: document.getElementById("play-icon"),
  progressCurrent: document.getElementById("progress-current"),
  progressTotal: document.getElementById("progress-total"),
  trackProgress: document.getElementById("track-progress"),
  volumeSlider: document.getElementById("volume-slider"),
  volumeValue: document.getElementById("volume-value"),
  voiceBadge: document.getElementById("voice-badge"),
  voiceToggleBtn: document.getElementById("voice-toggle-btn"),
  voiceBtnText: document.getElementById("voice-btn-text"),
  voiceStatus: document.getElementById("voice-status"),
  voiceTranscript: document.getElementById("voice-transcript"),
  gestureList: document.getElementById("gesture-list"),
  clearLogBtn: document.getElementById("clear-log-btn"),
  activityLog: document.getElementById("activity-log"),
};

const captureCanvas = document.createElement("canvas");
const captureCtx = captureCanvas.getContext("2d");
const overlayCtx = els.canvas.getContext("2d");

let stream = null;
let running = false;
let inFlight = false;
let lastTriggerTime = 0;
let frameCount = 0;
let fpsWindowStart = Date.now();
let voiceEnabled = false;
let recognition = null;
let recognitionActive = false;
let voiceFinalText = "";
let voiceInterimText = "";
let voiceLastSaid = "";
let voiceCommitTimer = null;
let currentTrack = null;

function pretty(value) {
  if (!value || value === "none") return "None";
  return GESTURE_META[value]?.label || value.replaceAll("_", " ");
}

function formatTime(ms) {
  const total = Math.max(0, Math.floor((ms || 0) / 1000));
  return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, "0")}`;
}

function logEvent(text, kind = "info") {
  const li = document.createElement("li");
  li.className = kind;
  const time = document.createElement("time");
  time.textContent = new Date().toLocaleTimeString([], { hour12: false });
  const span = document.createElement("span");
  span.textContent = text;
  li.append(time, span);
  els.activityLog.prepend(li);
  while (els.activityLog.children.length > 30) {
    els.activityLog.removeChild(els.activityLog.lastChild);
  }
}

function setIcon(button, iconId) {
  const use = button.querySelector("use");
  if (use) use.setAttribute("href", `#${iconId}`);
}

function renderTrack(track) {
  if (!track) return;
  currentTrack = track;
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
  setIcon(els.playIcon, track.is_playing ? "i-pause" : "i-play");

  els.likedPill.classList.toggle("hidden", !track.is_liked);
  els.likeBtn.classList.toggle("active", Boolean(track.is_liked));

  els.shufflePill.classList.toggle("hidden", !track.shuffle_state);
  els.shuffleBtn.classList.toggle("active", Boolean(track.shuffle_state));

  const muted = Boolean(track.is_muted) || track.volume_percent === 0;
  setIcon(els.muteBtn, muted ? "i-mute" : "i-volume");
  els.muteBtn.classList.toggle("active", muted);

  const volume = track.volume_percent;
  els.volumeSlider.disabled = !track.supports_volume || volume === null || volume === undefined;
  if (document.activeElement !== els.volumeSlider && !els.volumeSlider.disabled && volume !== null && volume !== undefined) {
    els.volumeSlider.value = String(volume);
  }
  const shown = muted ? 0 : Number(els.volumeSlider.value);
  els.volumeValue.textContent = `${shown}%`;
  els.volumeSlider.style.setProperty("--volume", `${shown}%`);

  const duration = track.duration_ms || 0;
  const progress = duration ? Math.min(100, ((track.progress_ms || 0) / duration) * 100) : 0;
  els.trackProgress.style.width = `${progress}%`;
  els.progressCurrent.textContent = formatTime(track.progress_ms);
  els.progressTotal.textContent = formatTime(duration);
}

async function refreshHealthAndTrack() {
  try {
    const [healthRes, trackRes] = await Promise.all([
      fetch("/health"),
      fetch("/spotify/current"),
    ]);
    if (healthRes.ok) {
      const h = await healthRes.json();
      els.modelBadge.textContent = h.using_trained_model ? `ML: ${h.model_type}` : `Model: ${h.model_type}`;
      els.modelBadge.className = `pill ${h.using_trained_model ? "pill-green" : "pill-amber"}`;

      els.spotifySetupHint.classList.toggle("hidden", Boolean(h.spotify_configured));
      if (h.demo_mode) {
        els.spotifyBadge.textContent = h.spotify_configured
          ? "Spotify: Demo Mode"
          : "Spotify: Setup needed";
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
      renderTrack((await trackRes.json()).current_track);
    }
  } catch (err) {
    logEvent(`Status check failed: ${err.message}`, "error");
  }
}

async function loadGestureMap() {
  try {
    const res = await fetch("/gesture-map");
    if (!res.ok) throw new Error(res.statusText);
    const data = await res.json();
    els.gestureList.innerHTML = "";
    for (const item of data.gestures) {
      const meta = GESTURE_META[item.gesture] || { icon: "✦", label: item.gesture };
      const li = document.createElement("li");
      li.innerHTML = `
        <span class="gesture-icon">${meta.icon}</span>
        <span class="gesture-copy"><strong>${meta.label}</strong><span>${item.help}</span></span>
        <span class="gesture-action">${item.label}</span>`;
      els.gestureList.appendChild(li);
    }
    if (data.stability) {
      els.thresholdText.textContent = `Needed ${Math.round(data.stability.confidence_threshold * 100)}%`;
    }
  } catch (err) {
    logEvent(`Gesture guide unavailable: ${err.message}`, "warn");
    els.gestureList.innerHTML = Object.entries(GESTURE_META)
      .filter(([key]) => key !== "neutral")
      .map(([key, meta]) => `<li><span class="gesture-icon">${meta.icon}</span><span class="gesture-copy"><strong>${meta.label}</strong></span></li>`)
      .join("");
  }
}

async function sendControl(action, options = {}) {
  const { gesture = null, value = null, force = true, source = "manual" } = options;
  try {
    const res = await fetch("/control", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ gesture, action, force, value }),
    });
    const data = await res.json();
    if (!res.ok) {
      logEvent(`Control error: ${data.detail || res.statusText}`, "error");
      return;
    }
    renderTrack(data.current_track);
    const label = source === "voice" ? "Voice" : source === "gesture" ? "Gesture" : "Manual";
    if (data.status === "executed") {
      logEvent(`${label}: ${data.message}`, "executed");
    } else if (data.status === "cooldown") {
      logEvent(data.message, "warn");
    } else {
      const kind = data.status === "error" || data.status === "auth_required" ? "error" : "warn";
      logEvent(`${label}: ${data.message || data.status}`, kind);
    }
  } catch (err) {
    logEvent(`Control request failed: ${err.message}`, "error");
  }
}

function drawLandmarks(landmarks, metadata = {}) {
  const w = els.canvas.width;
  const h = els.canvas.height;
  overlayCtx.clearRect(0, 0, w, h);
  if (!landmarks || landmarks.length !== 21) return;

  overlayCtx.lineWidth = 2.6;
  overlayCtx.strokeStyle = metadata.stable ? "#35e078" : "rgba(53, 224, 120, 0.65)";
  overlayCtx.shadowColor = "rgba(29, 185, 84, 0.5)";
  overlayCtx.shadowBlur = metadata.stable ? 14 : 6;
  for (const [i, j] of HAND_CONNECTIONS) {
    const a = landmarks[i];
    const b = landmarks[j];
    overlayCtx.beginPath();
    overlayCtx.moveTo(a.x * w, a.y * h);
    overlayCtx.lineTo(b.x * w, b.y * h);
    overlayCtx.stroke();
  }
  overlayCtx.shadowBlur = 0;

  const pinchActive = metadata.rejected_pinch === false && metadata.raw_gesture === "pinch";
  for (let i = 0; i < landmarks.length; i++) {
    const pt = landmarks[i];
    overlayCtx.fillStyle = pinchActive && (i === 4 || i === 8)
      ? "#f5b544"
      : "#f3f6fb";
    overlayCtx.beginPath();
    overlayCtx.arc(pt.x * w, pt.y * h, i === 0 || i === 4 || i === 8 ? 5 : 3.5, 0, Math.PI * 2);
    overlayCtx.fill();
  }
}

function renderPrediction(pred) {
  const meta = pred.metadata || {};
  const gesture = pred.hand_detected ? pred.gesture : "none";
  const action = meta.action;
  const confidence = pred.confidence || 0;
  const stability = Math.round((meta.stability || 0) * 100);

  els.gestureValue.textContent = pretty(gesture);
  els.gestureAction.textContent = action ? ACTION_TEXT[action] || action : "—";
  els.confidenceText.textContent = `${Math.round(confidence * 100)}%`;
  els.confidenceBar.style.width = `${Math.round(confidence * 100)}%`;
  els.confidenceBar.classList.toggle("locked", Boolean(meta.stable));
  els.stabilityText.textContent = meta.stable ? "Locked in" : `Holding ${stability}%`;
  els.lockRing.style.setProperty("--lock", stability);
  els.lockPercent.textContent = `${stability}%`;
  els.lockRing.classList.toggle("locked", Boolean(meta.stable));

  els.gestureName.textContent = pretty(gesture);
  if (!pred.hand_detected) {
    if (meta.hand_reason === "low_quality") {
      els.gestureHint.textContent = "Move your hand fully into frame";
      els.lockStatus.textContent = "Small or clipped hand ignored — no false trigger.";
    } else {
      els.gestureHint.textContent = "Show your hand to begin";
      els.lockStatus.textContent = "Waiting for hand…";
    }
  } else if (meta.swipe_hold) {
    els.gestureHint.textContent = "Swipe complete — hold steady";
    els.lockStatus.textContent = "Previous track fired. Keep still to re-arm the next gesture.";
  } else if (meta.moving) {
    els.gestureHint.textContent = "Hand moving — hold still to lock";
    els.lockStatus.textContent = "Static poses are paused while your hand is moving.";
  } else if (meta.stable) {
    els.gestureHint.textContent = "Locked — release to re-arm";
    els.lockStatus.textContent = "Locked in. Release the pose to trigger again.";
  } else if (meta.rejected_pinch) {
    els.gestureHint.textContent = "Pinch: touch thumb + index tips";
    els.lockStatus.textContent = "Keep the index pointing away from your palm; other fingers can relax.";
  } else if (gesture !== "none") {
    els.gestureHint.textContent = "Hold steady to lock";
    els.lockStatus.textContent = `Hold ${pretty(gesture)} steady to lock it in…`;
  } else {
    els.gestureHint.textContent = "Reading your pose…";
    els.lockStatus.textContent = "Waiting for a steady pose…";
  }

  const pose = meta.pose;
  if (pose?.finger_states?.length === 4) {
    const short = pose.finger_states.map((state) => state[0].toUpperCase()).join(" ");
    const ratio = Math.round(pose.pinch_ratio * 100);
    els.pinchReadout.textContent = `Fingers ${short} · pinch ${ratio}%`;
  } else if (meta.pinch) {
    const ratio = Math.round(meta.pinch.tip_ratio * 100);
    const limit = Math.round(meta.pinch.enter_ratio * 100);
    els.pinchReadout.textContent = `Pinch ${ratio}% / ${limit}%`;
  } else {
    els.pinchReadout.textContent = "Pose —";
  }

  const now = Date.now();
  if (els.autoTrigger.checked && meta.is_confident && action && now - lastTriggerTime > 800) {
    lastTriggerTime = now;
    sendControl(action, { gesture: pred.gesture, source: "gesture", force: false });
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

      captureCanvas.width = 480;
      captureCanvas.height = Math.round((480 * vh) / vw);
      captureCtx.save();
      captureCtx.scale(-1, 1);
      captureCtx.drawImage(els.video, -captureCanvas.width, 0, captureCanvas.width, captureCanvas.height);
      captureCtx.restore();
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
        drawLandmarks(pred.landmarks, pred.metadata || {});
        renderPrediction(pred);
      }

      frameCount += 1;
      const elapsed = Date.now() - fpsWindowStart;
      if (elapsed >= 1000) {
        els.fpsChip.textContent = `${Math.round((frameCount * 1000) / elapsed)} fps`;
        frameCount = 0;
        fpsWindowStart = Date.now();
      }
    } catch (err) {
      logEvent(`Frame error: ${err.message}`, "error");
    } finally {
      inFlight = false;
    }
  }
  setTimeout(() => requestAnimationFrame(processFrameLoop), 100);
}

async function startCamera() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false,
    });
    els.video.srcObject = stream;
    els.placeholder.classList.add("hidden");
    els.stageHud.classList.remove("hidden");
    els.gestureHud.classList.remove("hidden");
    els.stageFooter.classList.remove("hidden");
    els.toggleCamBtn.innerHTML = '<svg class="icon"><use href="#i-camera" /></svg><span>Stop webcam</span>';
    running = true;
    logEvent("Webcam started — hold a gesture steady to lock it.", "executed");
    processFrameLoop();
  } catch (err) {
    logEvent(`Camera access error: ${err.message}`, "error");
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
  els.stageHud.classList.add("hidden");
  els.gestureHud.classList.add("hidden");
  els.stageFooter.classList.add("hidden");
  els.toggleCamBtn.innerHTML = '<svg class="icon"><use href="#i-camera" /></svg><span>Start webcam</span>';
  els.gestureValue.textContent = "None";
  els.gestureAction.textContent = "—";
  logEvent("Webcam stopped.");
}

/* ---------- Voice commands ---------- */

const NUMBER_WORDS = {
  zero: 0, one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7,
  eight: 8, nine: 9, ten: 10, eleven: 11, twelve: 12, thirteen: 13,
  fourteen: 14, fifteen: 15, sixteen: 16, seventeen: 17, eighteen: 18,
  nineteen: 19, twenty: 20, thirty: 30, forty: 40, fifty: 50, sixty: 60,
  seventy: 70, eighty: 80, ninety: 90, hundred: 100,
};

function wordsToNumber(text) {
  const cleaned = String(text || "")
    .toLowerCase()
    .replace(/[\s-]+and[\s-]+/g, " ")
    .trim();
  if (/^\d{1,3}$/.test(cleaned)) {
    return Math.max(0, Math.min(100, Number(cleaned)));
  }
  const parts = cleaned.split(/[\s-]+/).filter(Boolean);
  if (!parts.length || parts.some((part) => NUMBER_WORDS[part] === undefined)) {
    return null;
  }
  let total = 0;
  let current = 0;
  for (const part of parts) {
    const value = NUMBER_WORDS[part];
    if (value === 100) {
      current = (current || 1) * 100;
    } else {
      current += value;
    }
  }
  return Math.max(0, Math.min(100, total + current));
}

function cleanVoiceName(text) {
  return String(text || "")
    .trim()
    .toLowerCase()
    .replace(/[.!?]+$/, "")
    .replace(/^(?:please|kindly)\s+/, "")
    .replace(/\s+(?:on\s+spotify|for\s+me|please)$/, "")
    .replace(/^(?:the|a|an|some|my)\s+/, "")
    .replace(/^(?:song|track)\s+by\s+/, "")
    .replace(/^(?:song|track)\s+/, "")
    .trim();
}

function isGenericPlay(command) {
  return /^(?:please\s+)?(?:play|play\s+pause|play\s+(?:the|some|my)?\s*(?:music|playlist|it|this|something)(?:\s+song)?|resume|continue(?:\s+music)?|start(?:\s+(?:the\s+)?music|\s+playback)?)$/.test(command);
}

function setVoiceStatus(text) {
  els.voiceStatus.textContent = text;
}

function currentVoiceText() {
  return `${voiceFinalText} ${voiceInterimText}`.replace(/\s+/g, " ").trim();
}

function renderVoiceTranscript(text, live = false) {
  const shown = String(text ?? voiceLastSaid).trim();
  els.voiceTranscript.textContent = shown ? `“${shown}”` : "Waiting for a command…";
  els.voiceTranscript.classList.toggle("empty", !shown);
  els.voiceTranscript.classList.toggle("live", Boolean(live));
}

function setVoiceUI() {
  els.voiceToggleBtn.classList.toggle("listening", voiceEnabled);
  els.voiceBtnText.textContent = voiceEnabled ? "Stop listening" : "Start listening";
  els.voiceBadge.textContent = voiceEnabled ? "Listening" : "Ready";
  els.voiceBadge.className = `pill ${voiceEnabled ? "pill-green" : "pill-muted"}`;
}

function clearVoiceCommitTimer() {
  if (voiceCommitTimer !== null) {
    window.clearTimeout(voiceCommitTimer);
    voiceCommitTimer = null;
  }
}

function commitVoiceUtterance({ restart = true } = {}) {
  clearVoiceCommitTimer();
  const spoken = currentVoiceText();
  voiceFinalText = "";
  voiceInterimText = "";
  renderVoiceTranscript();
  if (spoken) handleVoiceCommand(spoken);
  // Restarting the recognizer clears its result buffer, so each sentence is
  // handled once. The restart itself is automatic in recognition.onend.
  if (restart && voiceEnabled && recognition) {
    try { recognition.stop(); } catch (_) { /* already stopped */ }
  }
}

function scheduleVoiceCommit(immediate = false) {
  clearVoiceCommitTimer();
  if (immediate) {
    commitVoiceUtterance();
    return;
  }
  // A short pause after speech (or final punctuation) means the sentence is
  // complete — no need to press the stop button between commands.
  voiceCommitTimer = window.setTimeout(() => commitVoiceUtterance(), 900);
}

function handleVoiceCommand(text, fromChip = false) {
  const original = String(text || "").trim();
  const command = original.toLowerCase().replace(/[.!?]+$/, "").replace(/\s+/g, " ").trim();
  if (!command) return;

  voiceLastSaid = original;
  renderVoiceTranscript(original);
  setVoiceStatus(fromChip ? "Command sent from chip." : "Heard it — running the command.");

  if (/\b(stop listening|turn off voice|stop voice|close mic)\b/.test(command)) {
    if (voiceEnabled) toggleVoice();
    setVoiceStatus("Voice stopped. Last command stays on screen.");
    return;
  }
  if (/\b(help|commands|what can i say)\b/.test(command)) {
    setVoiceStatus("Try: play <song>, play artist <name>, next, back, like, mute, volume to 40, shuffle on, help.");
    logEvent("Voice: command list shown.");
    return;
  }

  if (/\b(?:shuffle off|turn off shuffle|turn (?:the )?shuffle off|disable shuffle|no shuffle)\b/.test(command)) {
    sendControl("set_shuffle", { value: false, source: "voice" });
    return;
  }
  if (/\b(?:shuffle on|turn (?:the )?shuffle on|enable shuffle)\b/.test(command)) {
    sendControl("set_shuffle", { value: true, source: "voice" });
    return;
  }
  if (/\bshuffle\b/.test(command)) {
    sendControl("shuffle", { source: "voice" });
    return;
  }

  if (/\b(?:volume up|turn (?:the )?volume up|louder|raise (?:the )?volume|crank (?:it|the volume) up|turn it up)\b/.test(command)) {
    sendControl("volume_up", { source: "voice" });
    return;
  }
  if (/\b(?:volume down|turn (?:the )?volume down|turn down (?:the )?volume|quieter|softer|lower (?:the )?volume|turn it down)\b/.test(command)) {
    sendControl("volume_down", { source: "voice" });
    return;
  }
  const volumeMatch = command.match(/\b(?:set\s+)?volume\s+(?:to\s+)?([\w-]+(?:\s+(?!percent\b)[\w-]+){0,2})(?:\s+percent)?\b/);
  if (volumeMatch) {
    const value = wordsToNumber(volumeMatch[1]);
    if (value !== null) {
      sendControl("set_volume", { value, source: "voice" });
      return;
    }
  }

  if (/\b(?:next|skip|forward|go forward|next track|next song|skip this(?: song)?)\b/.test(command)) {
    sendControl("next_track", { source: "voice" });
    return;
  }
  if (/\b(?:previous|back|go back|last track|previous track|previous song|rewind)\b/.test(command)) {
    sendControl("previous_track", { source: "voice" });
    return;
  }
  if (/\b(?:like|love|favorite|favourite|save this(?: song)?|add to liked(?: songs)?)\b/.test(command)) {
    sendControl("like_track", { source: "voice" });
    return;
  }

  const wantsUnmute = /\b(?:unmute|turn (?:the )?sound on|mute off)\b/.test(command);
  const wantsMute = /\b(?:mute|silence|turn (?:the )?sound off|mute on)\b/.test(command);
  if (wantsUnmute || wantsMute) {
    const isMuted = Boolean(currentTrack && (currentTrack.is_muted || currentTrack.volume_percent === 0));
    const knownUnmuted = Boolean(currentTrack && !isMuted);
    if ((wantsUnmute && knownUnmuted) || (wantsMute && isMuted)) {
      setVoiceStatus(wantsUnmute ? "Playback is already unmuted." : "Playback is already muted.");
      return;
    }
    sendControl("toggle_mute", { source: "voice" });
    return;
  }

  const artistMatch = command.match(/\bplay\s+(?:the\s+)?artist\s+(.+)/);
  if (artistMatch) {
    const value = cleanVoiceName(artistMatch[1]);
    if (value) {
      sendControl("play_artist", { value, source: "voice" });
      return;
    }
  }
  const songMatch = command.match(/\bplay\s+(?:the\s+)?(?:song|track)\s+(.+)/);
  if (songMatch) {
    const value = cleanVoiceName(songMatch[1]);
    if (value) {
      sendControl("play_track", { value, source: "voice" });
      return;
    }
  }
  if (isGenericPlay(command) || /\b(?:pause|stop music|stop playback|stop the music|halt)\b/.test(command)) {
    sendControl("play_pause", { source: "voice" });
    return;
  }
  const namedMatch = command.match(/^(?:please\s+)?(?:play|start\s+playing)\s+(.+)$/);
  if (namedMatch) {
    const value = cleanVoiceName(namedMatch[1]);
    if (value) {
      sendControl("play_track", { value, source: "voice" });
      return;
    }
  }

  setVoiceStatus(`Didn’t catch a command in “${original}”. Say “help” for examples.`);
  logEvent(`Voice: unrecognized command “${original}”.`, "warn");
}

function startRecognition() {
  if (!recognition || !voiceEnabled || recognitionActive) return;
  try {
    recognition.start();
    recognitionActive = true;
  } catch (_) { /* already starting */ }
}

function setupVoice() {
  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRecognition) {
    els.voiceToggleBtn.disabled = true;
    els.voiceBadge.textContent = "Unavailable";
    els.voiceStatus.textContent = "Voice works in Chrome, Edge or Safari. Use the buttons or keyboard in the meantime.";
    return;
  }

  recognition = new SpeechRecognition();
  recognition.continuous = true;
  recognition.interimResults = true;
  recognition.lang = "en-US";
  recognition.maxAlternatives = 1;

  recognition.onresult = (event) => {
    const finals = [];
    const interim = [];
    for (let i = 0; i < event.results.length; i++) {
      const text = (event.results[i][0] || {}).transcript || "";
      if (!text.trim()) continue;
      if (event.results[i].isFinal) finals.push(text.trim());
      else interim.push(text.trim());
    }
    voiceFinalText = finals.join(" ");
    voiceInterimText = interim.join(" ");
    const spoken = currentVoiceText();
    if (!spoken) return;
    renderVoiceTranscript(spoken, true);
    setVoiceStatus("Heard you — finishing the command…");
    scheduleVoiceCommit(/[.!?]$/.test(spoken));
  };
  recognition.onerror = (event) => {
    if (event.error === "not-allowed" || event.error === "service-not-allowed") {
      voiceEnabled = false;
      recognitionActive = false;
      clearVoiceCommitTimer();
      voiceFinalText = "";
      voiceInterimText = "";
      setVoiceUI();
      els.voiceBadge.textContent = "Blocked";
      els.voiceBadge.className = "pill pill-amber";
      setVoiceStatus("Microphone permission denied. Enable it in your browser settings, then retry.");
      renderVoiceTranscript();
      logEvent("Voice microphone permission denied.", "error");
    } else if (event.error === "no-speech") {
      voiceInterimText = "";
      renderVoiceTranscript();
      if (voiceEnabled) setVoiceStatus("Listening… say a command or a song name.");
    } else if (event.error !== "aborted") {
      logEvent(`Voice error: ${event.error}`, "warn");
    }
  };
  recognition.onend = () => {
    recognitionActive = false;
    if (!voiceEnabled) return;
    window.setTimeout(startRecognition, 300);
  };
}

function toggleVoice() {
  if (!recognition) return;
  voiceEnabled = !voiceEnabled;
  clearVoiceCommitTimer();
  voiceFinalText = "";
  voiceInterimText = "";
  setVoiceUI();
  if (voiceEnabled) {
    setVoiceStatus("Listening — say a command; it finishes automatically.");
    renderVoiceTranscript();
    startRecognition();
    logEvent("Voice control listening.", "executed");
  } else {
    recognitionActive = false;
    try { recognition.stop(); } catch (_) { /* already stopped */ }
    setVoiceStatus("Voice stopped. Your last command stays on screen.");
    renderVoiceTranscript();
    logEvent("Voice control stopped.");
  }
}

/* ---------- Wiring ---------- */

els.toggleCamBtn.addEventListener("click", () => (running ? stopCamera() : startCamera()));
els.placeholderStartBtn.addEventListener("click", startCamera);

document.querySelectorAll("[data-action]").forEach((btn) => {
  btn.addEventListener("click", () => sendControl(btn.dataset.action));
});

document.querySelectorAll("[data-voice]").forEach((chip) => {
  chip.addEventListener("click", () => handleVoiceCommand(chip.dataset.voice, true));
});

els.voiceToggleBtn.addEventListener("click", toggleVoice);

els.volumeSlider.addEventListener("input", () => {
  const value = Number(els.volumeSlider.value);
  els.volumeValue.textContent = `${value}%`;
  els.volumeSlider.style.setProperty("--volume", `${value}%`);
});
els.volumeSlider.addEventListener("change", () => {
  sendControl("set_volume", { value: Number(els.volumeSlider.value) });
});

els.clearLogBtn.addEventListener("click", () => { els.activityLog.innerHTML = ""; });

els.logoutBtn.addEventListener("click", async () => {
  await fetch("/auth/logout", { method: "POST" });
  logEvent("Disconnected Spotify token.");
  refreshHealthAndTrack();
});

document.addEventListener("keydown", (event) => {
  const target = event.target;
  if (target instanceof HTMLElement && (target.tagName === "INPUT" || target.tagName === "TEXTAREA" || target.isContentEditable)) return;
  if (event.metaKey || event.ctrlKey || event.altKey) return;

  const key = event.key.toLowerCase();
  if (event.code === "Space") {
    event.preventDefault();
    sendControl("play_pause");
  } else if (key === "arrowright") {
    sendControl("next_track");
  } else if (key === "arrowleft") {
    sendControl("previous_track");
  } else if (key === "l") {
    sendControl("like_track");
  } else if (key === "m") {
    sendControl("toggle_mute");
  } else if (key === "v") {
    toggleVoice();
  }
});

setupVoice();
loadGestureMap();
refreshHealthAndTrack();
setInterval(refreshHealthAndTrack, 5000);
