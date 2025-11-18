# server_fastapi.py
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import uvicorn
import torch
import torch.nn as nn
import numpy as np
import asyncio
import uuid

app = FastAPI()

# -----------------------
# Toy PyTorch model
# -----------------------
# This tiny model expects input shape: (batch, feature_dim)
# For demonstration we flatten landmarks into a fixed-length vector.
class ToySignModel(nn.Module):
    def __init__(self, input_dim=126, hidden=64, n_classes=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_classes),
            nn.LogSoftmax(dim=-1)
        )
        # a tiny vocabulary for demo
        self.vocab = ["hello","yes","no","help","thanks","I","need","you","please","sorry"]

    def forward(self, x):
        return self.net(x)

    def predict_text(self, x_numpy):
        # x_numpy: (feature_dim,) or (batch, feature_dim)
        if x_numpy.ndim == 1:
            x = torch.from_numpy(x_numpy.astype(np.float32)).unsqueeze(0)
        else:
            x = torch.from_numpy(x_numpy.astype(np.float32))
        with torch.no_grad():
            logits = self.forward(x)
            probs = torch.exp(logits)
            # collapse to demo vocab index via simple hashing for demo
            scores = probs.mean(dim=0).cpu().numpy()
            # pick top pseudo-index and map to vocab
            idx = int(np.argmax(scores) % len(self.vocab))
            return self.vocab[idx], float(np.max(scores))

# instantiate toy model (in prod, load your trained model weights)
MODEL = ToySignModel(input_dim=126, hidden=64)
MODEL.eval()

# -----------------------
# Utilities: preprocess landmarks -> feature vector
# -----------------------

def landmarks_to_feature(landmarks_payload):
    """Convert incoming landmarks JSON to a fixed-size numpy vector.
    Expected landmarks_payload: { 'left': [[{x,y,z},...], ...], 'right': [...], 'face': [...] }
    This demo flattens up to 21 points per hand (x,y) -> 84 dims and fills missing with zeros.
    """
    # We'll create a simple fixed-length vector: left 21*(x,y) + right 21*(x,y) + face 10*(x,y)
    vec = np.zeros(126, dtype=np.float32)
    try:
        # left hand
        lh = landmarks_payload.get('left', [])
        if len(lh) > 0 and isinstance(lh[0], list):
            lm = lh[0]
            for i in range(min(21, len(lm))):
                vec[i*2+0] = lm[i].get('x',0)
                vec[i*2+1] = lm[i].get('y',0)
        # right hand
        rh_offset = 42
        rh = landmarks_payload.get('right', [])
        if len(rh) > 0 and isinstance(rh[0], list):
            lm = rh[0]
            for i in range(min(21, len(lm))):
                vec[rh_offset + i*2+0] = lm[i].get('x',0)
                vec[rh_offset + i*2+1] = lm[i].get('y',0)
        # face (take first 10 points if present)
        face_offset = 84
        fc = landmarks_payload.get('face', [])
        if len(fc) > 0 and isinstance(fc, list) and len(fc[0])>0:
            lm = fc[0]
            for i in range(min(10, len(lm))):
                vec[face_offset + i*2+0] = lm[i].get('x',0)
                vec[face_offset + i*2+1] = lm[i].get('y',0)
    except Exception as e:
        # if unexpected shape, return zeros
        print('preprocessing error', e)
    return vec

# -----------------------
# Request models
# -----------------------
class LandmarkRequest(BaseModel):
    seq: int
    ts: int
    left: list | None = None
    right: list | None = None
    face: list | None = None

@app.post('/translate/sign')
async def translate_sign(payload: LandmarkRequest):
    # Convert payload to feature vector
    feat = landmarks_to_feature(payload.dict())
    text, conf = MODEL.predict_text(feat)
    # include tokens with simplistic split for demo
    tokens = [{'t':tok,'c':conf} for tok in text.split()]
    return JSONResponse({'text': text, 'confidence': conf, 'tokens': tokens})

@app.post('/avatar/generate')
async def avatar_generate(body: dict):
    # stub: return a placeholder video URL or chunk id
    text = body.get('text','')
    style = body.get('style','neutral')
    # In production: queue a generation job and return streaming endpoint or chunk id
    return JSONResponse({'videoUrl': f'https://example.com/avatar/{uuid.uuid4()}.webm', 'durationMs': 1200})

@app.post('/tts')
async def tts(body: dict):
    text = body.get('text','')
    # Stub: return a placeholder audio url. In production integrate Coqui/Polly/Google
    return JSONResponse({'audioUrl': f'https://example.com/tts/{uuid.uuid4()}.mp3'})

# -----------------------
# Simple WebSocket signaling (demo)
# -----------------------
# This simple broker relays messages between connected clients.
# For production replace with proper signaling + SFU.

active_ws: dict[str, WebSocket] = {}

@app.websocket('/ws/{client_id}')
async def websocket_endpoint(websocket: WebSocket, client_id: str):
    await websocket.accept()
    active_ws[client_id] = websocket
    try:
        while True:
            data = await websocket.receive_text()
            # Expect JSON messages with: {to: <client_id>, payload: {...}}
            import json
            m = json.loads(data)
            to = m.get('to')
            if to and to in active_ws:
                await active_ws[to].send_text(json.dumps({'from': client_id, 'payload': m.get('payload')}))
    except WebSocketDisconnect:
        del active_ws[client_id]

# -----------------------
# Run server
# -----------------------
if __name__ == '__main__':
    # use: python server_fastapi.py
    uvicorn.run('server_fastapi:app', host='0.0.0.0', port=8000, log_level='info')