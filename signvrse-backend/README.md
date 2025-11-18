# Signvrse+ Translation API Backend

Real-time sign language translation API built with FastAPI and PyTorch.

## Features

- **Sign-to-Text Translation**: Converts MediaPipe hand/face landmarks to text
- **Avatar Generation**: Generates sign language avatar animations from text
- **Text-to-Speech**: Synthesizes speech from text for hearing users
- **WebRTC Signaling**: WebSocket endpoint for peer-to-peer call coordination

## Quick Start

### Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Run Server

```bash
# Development mode (with auto-reload)
python server_fastapi.py

# Or using uvicorn directly
uvicorn server_fastapi:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at:
- **API**: http://localhost:8000
- **Interactive Docs**: http://localhost:8000/docs
- **OpenAPI Spec**: http://localhost:8000/openapi.json

### Docker Deployment

```bash
# Build image
docker build -t signvrse-api .

# Run container
docker run -p 8000:8000 signvrse-api
```

## API Endpoints

### Health Check
```bash
curl http://localhost:8000/
```

### Translate Sign Language
```bash
curl -X POST http://localhost:8000/translate/sign \
  -H 'Content-Type: application/json' \
  -d '{
    "seq": 1,
    "ts": 1700000000000,
    "left": [[{"x": 0.5, "y": 0.5, "z": 0}]],
    "right": [[{"x": 0.6, "y": 0.4, "z": 0}]],
    "face": []
  }'
```

### Generate Avatar
```bash
curl -X POST http://localhost:8000/avatar/generate \
  -H 'Content-Type: application/json' \
  -d '{
    "text": "How are you?",
    "style": "neutral"
  }'
```

### Text-to-Speech
```bash
curl -X POST http://localhost:8000/tts \
  -H 'Content-Type: application/json' \
  -d '{
    "text": "I need help",
    "voice": "neutral"
  }'
```

## Model Architecture

### Current (MVP)
- **Type**: Toy PyTorch model (Linear layers)
- **Input**: 126-dim feature vector (hand + face landmarks)
- **Output**: Text + confidence score
- **Vocabulary**: 35 common words/phrases

### Production Roadmap
- [ ] LSTM/Transformer for temporal modeling
- [ ] Expand vocabulary to 500-1500 phrases
- [ ] Add fingerspelling support
- [ ] Multi-language support (ASL, BSL, KSL)
- [ ] Real-time streaming inference

## WebSocket Signaling

Connect to WebSocket for WebRTC signaling:

```javascript
const ws = new WebSocket('ws://localhost:8000/ws/client_123');

// Send offer
ws.send(JSON.stringify({
  to: 'client_456',
  payload: {
    type: 'offer',
    sdp: '...'
  }
}));
```

## Performance Targets

- **Sign→Text Latency**: <600ms (MVP), <350ms (production)
- **Avatar Generation**: <700ms per segment
- **WebSocket Latency**: <50ms

## Development

### Project Structure
```
signvrse-backend/
├── server_fastapi.py    # Main API server
├── requirements.txt     # Python dependencies
├── Dockerfile          # Container configuration
├── openapi.yaml        # API specification
└── README.md          # This file
```

### Adding New Models

1. Create model class inheriting from `nn.Module`
2. Implement `predict_text()` method
3. Load model in `server_fastapi.py`
4. Update feature preprocessing if needed

### Testing

```bash
# Run all endpoints
python -m pytest tests/

# Test specific endpoint
curl -X POST http://localhost:8000/translate/sign -d @test_data.json
```

## License

MIT License - See LICENSE file for details
