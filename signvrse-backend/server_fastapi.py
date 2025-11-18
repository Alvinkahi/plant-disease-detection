# server_fastapi.py
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import uvicorn
import torch
import torch.nn as nn
import numpy as np
import uuid
import json
from typing import Optional, List, Dict, Any

app = FastAPI(title="Signvrse+ Translation API", version="0.1.0")

# Enable CORS for mobile app
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------
# Toy PyTorch model
# -----------------------
class ToySignModel(nn.Module):
    """
    Toy model for sign language recognition.
    Input: (batch, feature_dim) - flattened landmark features
    Output: (batch, n_classes) - log probabilities over vocabulary
    """
    def __init__(self, input_dim=126, hidden=128, n_classes=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden, n_classes),
            nn.LogSoftmax(dim=-1)
        )
        # Demo vocabulary - expand to 500-1500 phrases in production
        self.vocab = [
            "hello", "yes", "no", "help", "thanks", "I", "need", "you", 
            "please", "sorry", "good", "bad", "how", "what", "where",
            "when", "who", "why", "can", "cannot", "want", "have",
            "go", "come", "eat", "drink", "sleep", "work", "home",
            "family", "friend", "doctor", "emergency", "call", "message"
        ]

    def forward(self, x):
        return self.net(x)

    def predict_text(self, x_numpy):
        """
        Predict text from feature vector.
        Returns: (text, confidence)
        """
        if x_numpy.ndim == 1:
            x = torch.from_numpy(x_numpy.astype(np.float32)).unsqueeze(0)
        else:
            x = torch.from_numpy(x_numpy.astype(np.float32))
        
        with torch.no_grad():
            logits = self.forward(x)
            probs = torch.exp(logits)
            # Get top prediction
            scores = probs.mean(dim=0).cpu().numpy()
            idx = int(np.argmax(scores) % len(self.vocab))
            confidence = float(np.max(scores))
            return self.vocab[idx], confidence

# Initialize model
print("Loading sign recognition model...")
MODEL = ToySignModel(input_dim=126, hidden=128)
MODEL.eval()
print(f"Model loaded with vocabulary size: {len(MODEL.vocab)}")

# -----------------------
# Utilities: preprocess landmarks -> feature vector
# -----------------------

def landmarks_to_feature(landmarks_payload: dict) -> np.ndarray:
    """
    Convert incoming landmarks JSON to a fixed-size numpy vector.
    Expected landmarks_payload: { 'left': [[{x,y,z},...], ...], 'right': [...], 'face': [...] }
    
    Feature vector structure (126 dims):
    - Left hand: 21 landmarks × 2 coords (x,y) = 42 dims
    - Right hand: 21 landmarks × 2 coords (x,y) = 42 dims  
    - Face: 21 landmarks × 2 coords (x,y) = 42 dims
    """
    vec = np.zeros(126, dtype=np.float32)
    
    try:
        # Left hand (0-41)
        lh = landmarks_payload.get('left', [])
        if lh and isinstance(lh, list) and len(lh) > 0:
            lm = lh[0] if isinstance(lh[0], list) else lh
            for i in range(min(21, len(lm))):
                if isinstance(lm[i], dict):
                    vec[i*2+0] = lm[i].get('x', 0)
                    vec[i*2+1] = lm[i].get('y', 0)
        
        # Right hand (42-83)
        rh_offset = 42
        rh = landmarks_payload.get('right', [])
        if rh and isinstance(rh, list) and len(rh) > 0:
            lm = rh[0] if isinstance(rh[0], list) else rh
            for i in range(min(21, len(lm))):
                if isinstance(lm[i], dict):
                    vec[rh_offset + i*2+0] = lm[i].get('x', 0)
                    vec[rh_offset + i*2+1] = lm[i].get('y', 0)
        
        # Face (84-125)
        face_offset = 84
        fc = landmarks_payload.get('face', [])
        if fc and isinstance(fc, list):
            lm = fc[0] if (len(fc) > 0 and isinstance(fc[0], list)) else fc
            for i in range(min(21, len(lm))):
                if isinstance(lm[i], dict):
                    vec[face_offset + i*2+0] = lm[i].get('x', 0)
                    vec[face_offset + i*2+1] = lm[i].get('y', 0)
                    
    except Exception as e:
        print(f'Preprocessing error: {e}')
    
    return vec

# -----------------------
# Request/Response models
# -----------------------

class LandmarkRequest(BaseModel):
    seq: int
    ts: int
    left: Optional[List] = None
    right: Optional[List] = None
    face: Optional[List] = None

class TranslationResponse(BaseModel):
    text: str
    confidence: float
    tokens: List[dict]

class AvatarRequest(BaseModel):
    text: str
    style: Optional[str] = "neutral"

class TTSRequest(BaseModel):
    text: str
    voice: Optional[str] = "neutral"

# -----------------------
# API Endpoints
# -----------------------

@app.get("/")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "service": "Signvrse+ Translation API", "version": "0.1.0"}

@app.post('/translate/sign', response_model=TranslationResponse)
async def translate_sign(payload: LandmarkRequest):
    """
    Translate sign language landmarks to text.
    
    Input: Landmark coordinates from MediaPipe
    Output: Translated text with confidence score
    """
    try:
        # Convert payload to feature vector
        feat = landmarks_to_feature(payload.dict())
        
        # Run inference
        text, conf = MODEL.predict_text(feat)
        
        # Create token-level output (simplified for demo)
        tokens = [{'token': tok, 'confidence': conf} for tok in text.split()]
        
        return TranslationResponse(
            text=text,
            confidence=conf,
            tokens=tokens
        )
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": str(e), "text": "", "confidence": 0.0, "tokens": []}
        )

@app.post('/avatar/generate')
async def avatar_generate(body: AvatarRequest):
    """
    Generate avatar animation for given text.
    
    In production: Queue generation job and return streaming endpoint or chunk ID.
    For MVP: Return placeholder video URL.
    """
    text = body.text
    style = body.style
    
    # Stub: In production, this would trigger avatar rendering pipeline
    # Options: Pre-recorded mocap clips, parametric skeleton animation, or video synthesis
    
    video_id = str(uuid.uuid4())
    return JSONResponse({
        'videoUrl': f'https://cdn.signvrse.example/avatar/{video_id}.webm',
        'durationMs': len(text.split()) * 800,  # ~800ms per word
        'style': style,
        'status': 'ready'
    })

@app.post('/tts')
async def tts(body: TTSRequest):
    """
    Generate text-to-speech audio.
    
    In production: Integrate with Coqui TTS, Google Cloud TTS, or AWS Polly.
    For MVP: Return placeholder audio URL.
    """
    text = body.text
    voice = body.voice
    
    audio_id = str(uuid.uuid4())
    return JSONResponse({
        'audioUrl': f'https://cdn.signvrse.example/tts/{audio_id}.mp3',
        'durationMs': len(text.split()) * 600,  # ~600ms per word
        'voice': voice,
        'status': 'ready'
    })

# -----------------------
# WebSocket signaling (for WebRTC)
# -----------------------

# Store active WebSocket connections
active_connections: Dict[str, WebSocket] = {}

@app.websocket('/ws/{client_id}')
async def websocket_endpoint(websocket: WebSocket, client_id: str):
    """
    WebSocket endpoint for WebRTC signaling.
    
    Messages format:
    - Offer/Answer: {type: 'offer'|'answer', sdp: '...'}
    - ICE candidate: {type: 'ice', candidate: {...}}
    - Target routing: {to: 'client_id', payload: {...}}
    """
    await websocket.accept()
    active_connections[client_id] = websocket
    print(f"Client {client_id} connected. Active connections: {len(active_connections)}")
    
    try:
        while True:
            data = await websocket.receive_text()
            message = json.loads(data)
            
            # Route message to target client
            target_id = message.get('to')
            if target_id and target_id in active_connections:
                target_ws = active_connections[target_id]
                await target_ws.send_text(json.dumps({
                    'from': client_id,
                    'payload': message.get('payload')
                }))
            else:
                # Broadcast or echo back
                await websocket.send_text(json.dumps({
                    'type': 'ack',
                    'message': 'Message received',
                    'timestamp': message.get('ts', 0)
                }))
                
    except WebSocketDisconnect:
        if client_id in active_connections:
            del active_connections[client_id]
        print(f"Client {client_id} disconnected. Active connections: {len(active_connections)}")
    except Exception as e:
        print(f"WebSocket error for {client_id}: {e}")
        if client_id in active_connections:
            del active_connections[client_id]

# -----------------------
# Run server
# -----------------------

if __name__ == '__main__':
    print("Starting Signvrse+ Translation API...")
    print("Server will run on http://0.0.0.0:8000")
    print("API docs available at http://0.0.0.0:8000/docs")
    uvicorn.run(
        'server_fastapi:app',
        host='0.0.0.0',
        port=8000,
        log_level='info',
        reload=True
    )
