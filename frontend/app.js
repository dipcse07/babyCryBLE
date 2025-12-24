const moodEl = document.getElementById("mood");
const confEl = document.getElementById("confidence");
const bar = document.getElementById("barFill");
const card = document.getElementById("card");
const statusEl = document.getElementById("status");
const sound = document.getElementById("alertSound");

let lastMood = null;
let lastNotify = 0;

// CHANGE IP if opening from mobile
const ws = new WebSocket("ws://192.168.0.110:8000/ws/live");


ws.onopen = () => {
  statusEl.textContent = "Connected";
};

ws.onclose = () => {
  statusEl.textContent = "Disconnected";
};

ws.onmessage = (event) => {
  const data = JSON.parse(event.data);

  const mood = data.label;
  const confidence = Math.round(data.confidence * 100);

  moodEl.textContent = mood.replace("_", " ");
  confEl.textContent = `Confidence: ${confidence}%`;
  bar.style.width = confidence + "%";

  card.className = "card " + mood;

  handleNotification(mood, confidence);
};

function handleNotification(mood, confidence) {
  const now = Date.now();

  if (confidence < 70) return;
  if (mood === lastMood && now - lastNotify < 15000) return;

  lastMood = mood;
  lastNotify = now;

  if (Notification.permission === "granted") {
    new Notification("Baby Cry Alert", {
      body: `Mood: ${mood.replace("_", " ")} (${confidence}%)`
    });
  }

  sound.play().catch(() => {});
}

// Ask permission once
if ("Notification" in window) {
  Notification.requestPermission();
}
