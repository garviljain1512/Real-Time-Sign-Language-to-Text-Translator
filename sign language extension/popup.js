const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

const letterEl = document.getElementById("letter");
const wordEl = document.getElementById("word");

let ws;
let socketReady = false;

// safer websocket connect (handles localhost issues)
function connectWS() {
  ws = new WebSocket("ws://127.0.0.1:8000/translate");

  ws.onopen = () => {
    console.log("✅ WebSocket connected");
    socketReady = true;
  };

  ws.onerror = (e) => {
    console.log("❌ WS error — retrying...");
    socketReady = false;
    setTimeout(connectWS, 2000);
  };

  ws.onclose = () => {
    socketReady = false;
    setTimeout(connectWS, 2000);
  };

  ws.onmessage = (event) => {
    try {
      const data = JSON.parse(event.data);
      if (data.letter) letterEl.textContent = data.letter;
      if (data.word) wordEl.textContent = data.word;
    } catch {
      console.log("Bad WS data");
    }
  };
}

connectWS();

// CAMERA ACCESS
navigator.mediaDevices.getUserMedia({
  video: { width: 640, height: 480 }
})
.then(stream => video.srcObject = stream)
.catch(() => alert("Camera permission denied"));

// SEND FRAMES
setInterval(() => {
  if (!socketReady || video.readyState !== 4) return;

  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;

  ctx.drawImage(video, 0, 0);

  const base64 = canvas
    .toDataURL("image/jpeg", 0.7)
    .split(",")[1];

  ws.send(base64);

}, 400); // slightly slower = more stable
