/**
 * Live session log viewer — WebSocket client.
 *
 * Connects to /sessions/{session_id}/logs/ws and renders structured log
 * entries in a terminal-style display. Supports two modes:
 *
 *  - Append: permanent entries (no "s" flag).
 *  - Stream-replace: entries with "s":true update in place until finalized
 *    (msg:null).
 *
 * Entries are split into two panels:
 *  - Main (left):  stt, stt_interim, vad, llm, llm_stream, tts, tool
 *  - Warnings (right, collapsible): messages containing WARN: or ERROR:,
 *    and session-channel events.
 */

const LOG_CONTAINER = document.getElementById("log-container");
const WARNING_CONTAINER = document.getElementById("warning-container");
const STATUS_DOT = document.getElementById("status-dot");
const STATUS_TEXT = document.getElementById("status-text");
const SESSION_STATUS = document.getElementById("session-status");
const SAVE_BTN = document.getElementById("save-btn");
const WARNING_COUNT_EL = document.getElementById("warning-count");
const TOGGLE_BADGE_EL = document.getElementById("toggle-badge");
const WARNINGS_PANEL = document.getElementById("warnings-panel");

const VIDEO_PANEL = document.getElementById("video-panel");
const VIDEO_CANVAS = document.getElementById("video-canvas");
const VIDEO_CTX = VIDEO_CANVAS.getContext("2d");

/** Map of channel -> DOM element for currently active streams. */
const activeStreams = new Map();

/** Whether auto-scroll is enabled per panel. */
let autoScrollMain = true;
let autoScrollWarnings = true;

/** Maximum number of DOM entries to keep per panel. */
const MAX_DOM_ENTRIES = 3000;

/** Warning counter. */
let warningCount = 0;

/** Whether the session has ended / been saved. */
let sessionEnded = false;
let sessionSaved = false;

// ---------------------------------------------------------------------------
// Auto-scroll detection
// ---------------------------------------------------------------------------

LOG_CONTAINER.addEventListener("scroll", () => {
  const threshold = 40;
  autoScrollMain =
    LOG_CONTAINER.scrollHeight -
      LOG_CONTAINER.scrollTop -
      LOG_CONTAINER.clientHeight <
    threshold;
});

WARNING_CONTAINER.addEventListener("scroll", () => {
  const threshold = 40;
  autoScrollWarnings =
    WARNING_CONTAINER.scrollHeight -
      WARNING_CONTAINER.scrollTop -
      WARNING_CONTAINER.clientHeight <
    threshold;
});

function scrollToBottom(container, auto) {
  if (auto) container.scrollTop = container.scrollHeight;
}

function trimOldEntries(container) {
  while (container.children.length > MAX_DOM_ENTRIES) {
    container.removeChild(container.firstChild);
  }
}

// ---------------------------------------------------------------------------
// Video feed
// ---------------------------------------------------------------------------

/** Whether the video panel is currently visible. */
let videoVisible = false;
/** Whether the canvas has been sized from the first frame. */
let videoSizeSet = false;
/** Whether a frame is currently being decoded. */
let framePending = false;

function clearAll() {
  LOG_CONTAINER.innerHTML = "";
  WARNING_CONTAINER.innerHTML = "";
  activeStreams.clear();
  warningCount = 0;
  updateWarningBadge();
  videoVisible = false;
  videoSizeSet = false;
  framePending = false;
  VIDEO_PANEL.classList.remove("visible");
}

const _frameImg = new Image();
_frameImg.onload = () => {
  if (!videoSizeSet) {
    const aspect = _frameImg.width / _frameImg.height;
    VIDEO_CANVAS.width = 320;
    VIDEO_CANVAS.height = Math.round(320 / aspect);
    videoSizeSet = true;
  }
  VIDEO_CTX.drawImage(_frameImg, 0, 0, VIDEO_CANVAS.width, VIDEO_CANVAS.height);
  framePending = false;
  if (!videoVisible) {
    videoVisible = true;
    VIDEO_PANEL.classList.add("visible");
  }
};

function handleVideoFrame(base64) {
  if (framePending) return; // drop frame if previous hasn't decoded yet
  framePending = true;
  _frameImg.src = "data:image/jpeg;base64," + base64;
}

// ---------------------------------------------------------------------------
// Warnings panel toggle
// ---------------------------------------------------------------------------

function toggleWarnings() {
  document.body.classList.toggle("warnings-collapsed");
  WARNINGS_PANEL.classList.toggle("collapsed");
}

// Expose to onclick
window.toggleWarnings = toggleWarnings;

function updateWarningBadge() {
  const text = String(warningCount);
  WARNING_COUNT_EL.textContent = text;
  TOGGLE_BADGE_EL.textContent = text;
  const cls = warningCount === 0 ? "zero" : "";
  WARNING_COUNT_EL.className = cls;
  TOGGLE_BADGE_EL.className = "badge " + cls;
}

// ---------------------------------------------------------------------------
// Entry routing
// ---------------------------------------------------------------------------

/** Returns true if an entry should go to the warnings panel. */
function isWarning(entry) {
  if (entry.ch === "session") return true;
  if (
    typeof entry.msg === "string" &&
    (entry.msg.startsWith("WARN:") || entry.msg.startsWith("ERROR:"))
  )
    return true;
  return false;
}

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------

const CHANNEL_COLORS = {
  stt: "#38bdf8",
  stt_interim: "#38bdf8",
  vad: "#a78bfa",
  llm: "#34d399",
  llm_stream: "#34d399",
  tts: "#fb923c",
  tool: "#f472b6",
  session: "#94a3b8",
};

function channelColor(channel) {
  return CHANNEL_COLORS[channel] || "#94a3b8";
}

function formatTimestamp(unixSeconds) {
  if (unixSeconds == null || isNaN(unixSeconds)) return "--:--:--.---";
  const d = new Date(unixSeconds * 1000);
  const hh = String(d.getHours()).padStart(2, "0");
  const mm = String(d.getMinutes()).padStart(2, "0");
  const ss = String(d.getSeconds()).padStart(2, "0");
  const ms = String(d.getMilliseconds()).padStart(3, "0");
  return `${hh}:${mm}:${ss}.${ms}`;
}

function createLogEntry(entry) {
  const el = document.createElement("div");
  el.className = "log-entry";

  // Colour warning/error entries
  if (typeof entry.msg === "string") {
    if (entry.msg.startsWith("ERROR:")) el.classList.add("error-entry");
    else if (entry.msg.startsWith("WARN:")) el.classList.add("warning-entry");
  }

  const ts = document.createElement("span");
  ts.className = "log-ts";
  ts.textContent = formatTimestamp(entry.t);

  const ch = document.createElement("span");
  ch.className = "log-ch";
  ch.textContent = entry.ch;
  ch.style.color = channelColor(entry.ch);

  const msg = document.createElement("span");
  msg.className = "log-msg";
  msg.textContent = entry.msg || "";

  el.appendChild(ts);
  el.appendChild(ch);
  el.appendChild(msg);
  return el;
}

function handleMessage(entry) {
  // Skip non-log entries (e.g. _video frames) that lack standard fields
  if (entry._video || entry._meta || entry.t == null) return;

  const warn = isWarning(entry);

  if (entry.s) {
    // Stream-replace mode — these always go to the main panel
    if (entry.msg === null) {
      const existing = activeStreams.get(entry.ch);
      if (existing) {
        existing.classList.add("finalized");
        activeStreams.delete(entry.ch);
      }
    } else if (activeStreams.has(entry.ch)) {
      const el = activeStreams.get(entry.ch);
      el.querySelector(".log-msg").textContent = entry.msg;
      el.querySelector(".log-ts").textContent = formatTimestamp(entry.t);
    } else {
      const el = createLogEntry(entry);
      el.classList.add("streaming");
      LOG_CONTAINER.appendChild(el);
      activeStreams.set(entry.ch, el);
    }
    trimOldEntries(LOG_CONTAINER);
    scrollToBottom(LOG_CONTAINER, autoScrollMain);
  } else if (warn) {
    // Warnings panel
    const el = createLogEntry(entry);
    WARNING_CONTAINER.appendChild(el);
    warningCount++;
    updateWarningBadge();
    trimOldEntries(WARNING_CONTAINER);
    scrollToBottom(WARNING_CONTAINER, autoScrollWarnings);
  } else {
    // Main panel
    const el = createLogEntry(entry);
    LOG_CONTAINER.appendChild(el);
    trimOldEntries(LOG_CONTAINER);
    scrollToBottom(LOG_CONTAINER, autoScrollMain);
  }
}

// ---------------------------------------------------------------------------
// Session state
// ---------------------------------------------------------------------------

function updateSessionStatus() {
  if (sessionSaved) {
    SESSION_STATUS.textContent = "SAVED";
    SESSION_STATUS.className = "saved";
    SAVE_BTN.textContent = "Saved";
    SAVE_BTN.className = "saved";
  } else if (sessionEnded) {
    SESSION_STATUS.textContent = "ENDED";
    SESSION_STATUS.className = "ended";
  } else {
    SESSION_STATUS.className = "";
  }
}

function handleMeta(meta) {
  if (meta.ended) sessionEnded = true;
  if (meta.saved) sessionSaved = true;
  updateSessionStatus();
}

async function saveLogs() {
  if (sessionSaved) return;
  try {
    const res = await fetch(`/sessions/${sessionId}/logs/save`, {
      method: "POST",
    });
    if (res.ok) {
      sessionSaved = true;
      updateSessionStatus();
    }
  } catch (e) {
    console.error("Failed to save logs:", e);
  }
}

// Expose to onclick
window.saveLogs = saveLogs;

// ---------------------------------------------------------------------------
// WebSocket connection
// ---------------------------------------------------------------------------

const sessionId = window.location.pathname
  .split("/sessions/")[1]
  ?.split("/")[0];

let ws = null;
let reconnectDelay = 1000;

function setStatus(connected) {
  STATUS_DOT.className =
    "status-dot " + (connected ? "connected" : "disconnected");
  STATUS_TEXT.textContent = connected ? "Connected" : "Disconnected";
}

function connect() {
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  const url = `${protocol}//${window.location.host}/sessions/${sessionId}/logs/ws`;

  ws = new WebSocket(url);

  ws.onopen = () => {
    setStatus(true);
    reconnectDelay = 1000;
    clearAll();
  };

  ws.onmessage = (event) => {
    try {
      const data = JSON.parse(event.data);
      if (data._video) {
        handleVideoFrame(data.img);
      } else if (data._meta) {
        handleMeta(data);
      } else if (Array.isArray(data)) {
        data.forEach(handleMessage);
      } else {
        handleMessage(data);
      }
    } catch (e) {
      console.error("Failed to parse log message:", e);
    }
  };

  ws.onclose = () => {
    setStatus(false);
    setTimeout(() => {
      reconnectDelay = Math.min(reconnectDelay * 1.5, 10000);
      connect();
    }, reconnectDelay);
  };

  ws.onerror = () => {
    ws.close();
  };
}

connect();
