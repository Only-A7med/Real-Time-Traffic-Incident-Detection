"use strict";

const state = { alerts: new Map(), camera: null };

const el = (id) => document.getElementById(id);

function label(type) {
  return type.replace("_", " ");
}

function formatTime(seconds) {
  return new Date(seconds * 1000).toLocaleTimeString();
}

async function getJson(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  return response.json();
}

async function refreshHealth() {
  const pill = el("health");
  try {
    const health = await getJson("/health");
    pill.textContent = `${health.status} · model ${health.model_version}`;
    pill.className = `pill ${health.status === "ok" ? "ok" : "bad"}`;
  } catch (error) {
    pill.textContent = "service unreachable";
    pill.className = "pill bad";
  }
}

async function refreshDrift() {
  const pill = el("drift");
  try {
    const drift = await getJson("/drift");
    if (!drift.reference_loaded) {
      pill.textContent = "drift: no reference";
      pill.className = "pill";
      return;
    }
    const camera = drift.cameras[state.camera];
    const scores = camera ? Object.values(camera.psi) : [];
    if (!scores.length) {
      pill.textContent = "drift: warming up";
      pill.className = "pill";
      return;
    }
    const worst = Math.max(...scores);
    pill.textContent =
      `drift PSI ${worst.toFixed(2)}` +
      (camera.drifting ? ` · ${drift.labelling_queue_frames} frames queued` : "");
    pill.className = `pill ${camera.drifting ? "warn" : "ok"}`;
  } catch (error) {
    pill.textContent = "drift: n/a";
    pill.className = "pill";
  }
}

async function loadCameras() {
  const cameras = await getJson("/cameras");
  const select = el("camera-select");
  const filter = el("filter-camera");
  select.innerHTML = "";
  for (const camera of cameras) {
    select.add(new Option(camera.camera_id, camera.camera_id));
    filter.add(new Option(camera.camera_id, camera.camera_id));
  }
  if (cameras.length) showCamera(cameras[0].camera_id);
}

function showCamera(cameraId) {
  state.camera = cameraId;
  el("camera-select").value = cameraId;
  el("stream").src = `/cameras/${encodeURIComponent(cameraId)}/stream`;
}

async function refreshCameraInfo() {
  if (!state.camera) return;
  try {
    const cameras = await getJson("/cameras");
    const camera = cameras.find((c) => c.camera_id === state.camera);
    if (camera) {
      el("camera-info").textContent =
        `${camera.status} · ${camera.fps} fps · ${camera.frames} frames · ` +
        `${camera.dropped_frames} dropped`;
    }
  } catch (error) {
    el("camera-info").textContent = "";
  }
}

function matchesFilters(alert) {
  const camera = el("filter-camera").value;
  const type = el("filter-type").value;
  return (!camera || alert.camera_id === camera) && (!type || alert.event_type === type);
}

function renderAlerts(newId) {
  const list = el("alert-list");
  list.innerHTML = "";
  const alerts = [...state.alerts.values()]
    .filter(matchesFilters)
    .sort((a, b) => (b.wall_time || 0) - (a.wall_time || 0));
  for (const alert of alerts) {
    const item = document.createElement("li");
    item.dataset.type = alert.event_type;
    if (alert.id === newId) item.classList.add("new");
    const ongoing = alert.end_ts === null || alert.end_ts === undefined;
    const duration = ongoing ? "ongoing" : `${(alert.end_ts - alert.start_ts).toFixed(1)} s`;
    item.innerHTML = `
      <div class="alert-head">
        <span class="alert-type"></span>
        <span class="muted"></span>
      </div>
      <div class="alert-meta"></div>`;
    item.querySelector(".alert-type").textContent = label(alert.event_type);
    item.querySelector(".muted").textContent = formatTime(alert.wall_time);
    item.querySelector(".alert-meta").textContent =
      `${alert.camera_id} · tracks ${alert.track_ids.join(", ")} · ` +
      `confidence ${alert.confidence.toFixed(2)} · ${duration}`;
    item.addEventListener("click", () => playClip(alert));
    list.appendChild(item);
  }
  el("no-alerts").hidden = alerts.length > 0;
}

async function loadAlerts() {
  const alerts = await getJson("/alerts?limit=200");
  for (const alert of alerts) state.alerts.set(alert.id, alert);
  renderAlerts();
}

function playClip(alert) {
  const panel = el("clip-panel");
  el("clip-title").textContent =
    `${label(alert.event_type)} · ${alert.camera_id} · ${formatTime(alert.wall_time)}`;
  const video = el("clip");
  video.src = `/alerts/${alert.id}/clip?t=${Date.now()}`;
  video.onerror = () => {
    el("clip-title").textContent += " · clip not ready yet, try again in a few seconds";
  };
  panel.hidden = false;
  video.play().catch(() => {});
}

function connectSocket() {
  const scheme = location.protocol === "https:" ? "wss" : "ws";
  const socket = new WebSocket(`${scheme}://${location.host}/ws/alerts`);
  socket.onmessage = (message) => {
    const event = JSON.parse(message.data);
    const existing = state.alerts.get(event.event_id) || {};
    state.alerts.set(event.event_id, {
      ...existing,
      id: event.event_id,
      camera_id: event.camera_id,
      event_type: event.event_type,
      start_ts: event.start_ts,
      end_ts: event.end_ts,
      track_ids: event.track_ids,
      confidence: event.confidence,
      wall_time: existing.wall_time || Date.now() / 1000,
    });
    renderAlerts(event.phase === "started" ? event.event_id : undefined);
  };
  socket.onclose = () => setTimeout(connectSocket, 2000);
}

el("camera-select").addEventListener("change", (e) => showCamera(e.target.value));
el("filter-camera").addEventListener("change", () => renderAlerts());
el("filter-type").addEventListener("change", () => renderAlerts());
el("clip-close").addEventListener("click", () => {
  el("clip").pause();
  el("clip-panel").hidden = true;
});

refreshHealth();
loadCameras().catch(() => {});
loadAlerts().catch(() => {});
connectSocket();
setInterval(refreshHealth, 5000);
setInterval(refreshCameraInfo, 2000);
setInterval(refreshDrift, 5000);
