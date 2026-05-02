const LEVEL_THRESHOLDS = { low: 0.1, medium: 0.4, high: 0.7 };
const SESSION_URL = window.location.pathname;
const SESSION_ID = SESSION_URL.split("/").pop();

const audioTracks = new Map();
let peerConnection = null;
let audioContext = null;
let videoElement = null;

const statusElement = document.getElementById("status");
const sessionIdElement = document.getElementById("session-id");
const connectButton = document.getElementById("connect-button");
const connectOverlay = document.getElementById("connect-overlay");
const videoContainer = document.getElementById("video-container");
const audioIndicators = document.getElementById("audio-indicators");

function setStatus(message, state = "") {
  statusElement.textContent = message;
  statusElement.className = "status " + state;
}

function createPeerConnection() {
  const configuration = {
    bundlePolicy: "max-bundle",
    iceServers: [{ urls: "stun:stun.l.google.com:19302" }],
  };

  const connection = new RTCPeerConnection(configuration);

  connection.addEventListener("iceconnectionstatechange", () => {
    console.log("ICE connection state:", connection.iceConnectionState);
    if (connection.iceConnectionState === "connected") {
      setStatus("Connected", "connected");
      // Hide the connect overlay once connected
      connectOverlay.classList.add("hidden");
    } else if (
      connection.iceConnectionState === "disconnected" ||
      connection.iceConnectionState === "failed"
    ) {
      setStatus("Disconnected", "error");
      connectButton.disabled = false;
      connectOverlay.classList.remove("hidden");
    }
  });

  connection.addEventListener("track", (event) => {
    // Use first stream or create one from the track
    const stream = event.streams[0] || new MediaStream([event.track]);
    console.log(`Received ${event.track.kind} track`, event.track, stream);
    if (event.track.kind === "audio") {
      handleAudioTrack(event.track, stream);
    } else if (event.track.kind === "video") {
      handleVideoTrack(event.track, stream);
    } else {
      console.error("Unknown track kind:", event.track.kind);
    }
  });

  return connection;
}

function handleAudioTrack(track, stream) {
  const trackId = track.id;
  const label = track.label || "Audio";

  if (audioTracks.has(trackId)) {
    return;
  }

  const audioElement = document.createElement("audio");
  audioElement.onstalled = () => console.warn("Audio stall");
  audioElement.srcObject = stream;
  audioElement.style.display = "none";
  document.body.appendChild(audioElement);

  if (!audioContext) {
    audioContext = new AudioContext();
  }

  // Resume AudioContext if suspended (required after user interaction)
  if (audioContext.state === "suspended") {
    audioContext.resume();
  }

  // Explicitly play the audio element
  audioElement.play().catch((error) => {
    console.error("Failed to play audio:", error);
  });

  const sourceNode = audioContext.createMediaStreamSource(stream);
  const analyserNode = audioContext.createAnalyser();
  analyserNode.fftSize = 256;
  sourceNode.connect(analyserNode);

  // Create audio indicator
  const indicator = document.createElement("div");
  indicator.className = "audio-indicator";
  indicator.id = "audio-" + trackId;

  const labelElement = document.createElement("div");
  labelElement.className = "audio-label";
  labelElement.textContent = label;

  const meterElement = document.createElement("div");
  meterElement.className = "level-meter";

  const dotLow = document.createElement("div");
  dotLow.className = "dot";
  const dotMedium = document.createElement("div");
  dotMedium.className = "dot";
  const dotHigh = document.createElement("div");
  dotHigh.className = "dot";

  meterElement.appendChild(dotLow);
  meterElement.appendChild(dotMedium);
  meterElement.appendChild(dotHigh);

  indicator.appendChild(labelElement);
  indicator.appendChild(meterElement);
  audioIndicators.appendChild(indicator);

  const trackData = {
    track,
    stream,
    audioElement,
    analyserNode,
    indicator,
    dots: { low: dotLow, medium: dotMedium, high: dotHigh },
    animationFrameId: null,
  };

  audioTracks.set(trackId, trackData);

  startLevelAnimation(trackId);

  track.addEventListener("ended", () => {
    console.log(`Audio track ${label} ended`);
    removeAudioTrack(trackId);
  });
}

function calculateAudioLevel(analyserNode) {
  const bufferLength = analyserNode.frequencyBinCount;
  const dataArray = new Uint8Array(bufferLength);
  analyserNode.getByteFrequencyData(dataArray);

  let sum = 0;
  for (let i = 0; i < bufferLength; i++) {
    sum += dataArray[i] * dataArray[i];
  }
  const rms = Math.sqrt(sum / bufferLength);
  return rms / 255;
}

function startLevelAnimation(trackId) {
  const trackData = audioTracks.get(trackId);
  if (!trackData) {
    return;
  }

  function updateLevel() {
    const data = audioTracks.get(trackId);
    if (!data) {
      return;
    }

    const level = calculateAudioLevel(data.analyserNode);

    data.dots.low.className = level > LEVEL_THRESHOLDS.low ? "dot low" : "dot";
    data.dots.medium.className =
      level > LEVEL_THRESHOLDS.medium ? "dot medium" : "dot";
    data.dots.high.className =
      level > LEVEL_THRESHOLDS.high ? "dot high" : "dot";

    data.animationFrameId = requestAnimationFrame(updateLevel);
  }

  trackData.animationFrameId = requestAnimationFrame(updateLevel);
}

function removeAudioTrack(trackId) {
  const trackData = audioTracks.get(trackId);
  if (!trackData) {
    return;
  }

  if (trackData.animationFrameId) {
    cancelAnimationFrame(trackData.animationFrameId);
  }

  trackData.audioElement.pause();
  trackData.audioElement.srcObject = null;
  trackData.audioElement.remove();
  trackData.indicator.remove();

  audioTracks.delete(trackId);
}

function handleVideoTrack(track, stream) {
  // Only handle a single video stream - replace any existing one
  if (videoElement) {
    videoElement.srcObject = stream;
    return;
  }

  videoElement = document.createElement("video");
  videoElement.srcObject = stream;
  videoElement.autoplay = true;
  videoElement.playsInline = true;
  videoElement.muted = true;

  videoContainer.appendChild(videoElement);

  track.addEventListener("ended", () => {
    removeVideoTrack();
  });
}

function removeVideoTrack() {
  if (videoElement) {
    videoElement.pause();
    videoElement.srcObject = null;
    videoElement.remove();
    videoElement = null;
  }
}

function waitForIceGathering() {
  return new Promise((resolve) => {
    if (peerConnection.iceGatheringState === "complete") {
      resolve();
    } else {
      const checkState = () => {
        if (peerConnection.iceGatheringState === "complete") {
          peerConnection.removeEventListener(
            "icegatheringstatechange",
            checkState,
          );
          resolve();
        }
      };
      peerConnection.addEventListener("icegatheringstatechange", checkState);
    }
  });
}

async function connect() {
  connectButton.disabled = true;
  sessionIdElement.textContent = "Session: " + SESSION_ID;

  try {
    const response = await fetch(`/sessions/${SESSION_ID}/webrtc`, {
      method: "POST",
    });
    if (!response.ok) {
      const errorData = await response.json().catch(() => ({}));
      throw new Error(
        errorData.error || "Failed to fetch session: " + response.status,
      );
    }

    const offer = await response.json();

    peerConnection = createPeerConnection();

    await peerConnection.setRemoteDescription({
      type: offer.type,
      sdp: offer.sdp,
    });

    const answer = await peerConnection.createAnswer();
    await peerConnection.setLocalDescription(answer);

    await waitForIceGathering();

    const answerResponse = await fetch(`/sessions/${SESSION_ID}/answer`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        type: peerConnection.localDescription.type,
        sdp: peerConnection.localDescription.sdp,
      }),
    });

    if (!answerResponse.ok) {
      throw new Error("Failed to send answer: " + answerResponse.status);
    }

    setStatus("Negotiating...");
  } catch (error) {
    console.error("Connection error:", error);
    setStatus("Connection failed: " + error.message, "error");
    connectButton.disabled = false;
    cleanup();
  }
}

function cleanup() {
  for (const trackId of audioTracks.keys()) {
    removeAudioTrack(trackId);
  }

  removeVideoTrack();

  if (peerConnection) {
    peerConnection.close();
    peerConnection = null;
  }

  if (audioContext) {
    audioContext.close();
    audioContext = null;
  }
}

connectButton.addEventListener("click", connect);
