from pathlib import Path
from typing import List
import base64

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from .audio_buffer import AudioBuffer
from .classifier import CryClassifier

app = FastAPI()

# -------- paths --------
BASE_DIR = Path(__file__).resolve().parent.parent

clf = CryClassifier(
    ckpt_path=str(BASE_DIR / "model" / "best_tcn.pth"),
    labels_path=str(BASE_DIR / "model" / "labels.json"),
)

buffer = AudioBuffer(seconds=6, sr=16000)

# active frontend clients
clients: List[WebSocket] = []


# ===============================
# ESP32 → audio stream
# ===============================
@app.websocket("/ws/audio")
async def ws_audio(ws: WebSocket):
    await ws.accept()
    print("🎤 Device connected")

    try:
        while True:
            b64 = await ws.receive_text()
            pcm = base64.b64decode(b64)
            buffer.add(pcm)

            if buffer.ready():
                pred = clf.predict(buffer.pop())
                await broadcast(pred)

    except WebSocketDisconnect:
        print("🎤 Device disconnected")


# ===============================
# Browser → live results
# ===============================
@app.websocket("/ws/live")
async def ws_live(ws: WebSocket):
    await ws.accept()
    clients.append(ws)
    print("📺 Frontend connected")

    try:
        while True:
            # keep socket alive (frontend may not send anything)
            await ws.receive_text()
    except WebSocketDisconnect:
        if ws in clients:
            clients.remove(ws)
        print("📺 Frontend disconnected")


# ===============================
# Safe broadcast
# ===============================
async def broadcast(data: dict):
    dead = []

    for ws in clients:
        try:
            await ws.send_json(data)
        except Exception:
            dead.append(ws)

    for ws in dead:
        if ws in clients:
            clients.remove(ws)


# ===============================
# Health check
# ===============================
@app.get("/health")
def health():
    return {"ok": True}
