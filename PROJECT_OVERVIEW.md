# Signvrse+ - Sign Language Interpretation Platform

## Project Overview

Signvrse+ is a mobile-first VoIP application that provides real-time bidirectional sign language interpretation. The app enables seamless communication between deaf and hearing users through:

- **Sign → Text/Speech**: Real-time translation of sign language gestures to text and synthesized speech
- **Text/Speech → Avatar Sign**: Conversion of spoken/written language to animated sign language avatar
- **Grey-Themed UI**: Modern, accessible interface with consistent grey color palette
- **WebRTC Communication**: Low-latency peer-to-peer connections for real-time interaction

## Architecture

### Backend (FastAPI + PyTorch)
**Location**: `/vercel/sandbox/signvrse-backend/`

- **Translation API**: REST endpoints for sign recognition, avatar generation, and TTS
- **ML Model**: PyTorch-based sign language recognition (toy model, expandable to LSTM/Transformer)
- **WebSocket Signaling**: Real-time WebRTC coordination
- **Feature Processing**: Converts MediaPipe landmarks to 126-dim feature vectors

**Key Files**:
- `server_fastapi.py` - Main API server with all endpoints
- `requirements.txt` - Python dependencies
- `Dockerfile` - Container configuration
- `openapi.yaml` - API specification
- `test_api.sh` - API testing script

### Mobile App (React Native + Expo)
**Location**: `/vercel/sandbox/signvrse-mobile/`

- **MediaPipe Integration**: Real-time hand tracking via WebView
- **WebRTC Data Channels**: Streams landmarks to backend
- **Grey Theme UI**: Consistent color palette and modern design
- **Real-time Translation**: Live display of recognized signs

**Key Files**:
- `App.tsx` - Main application component
- `package.json` - Dependencies and scripts
- `app.json` - Expo configuration

## Technology Stack

### Backend
- **Framework**: FastAPI 0.104+
- **ML**: PyTorch 2.1+
- **WebSocket**: Native WebSockets for signaling
- **Deployment**: Docker, Uvicorn

### Mobile
- **Framework**: React Native 0.72+ with Expo 49+
- **WebRTC**: react-native-webrtc
- **MediaPipe**: Hands model via WebView
- **Language**: TypeScript

## Color Palette (Grey Theme)

- **Background**: #F2F3F5 (very light grey)
- **Cards/Panels**: #E6E9ED (light grey)
- **Primary UI**: #BFC4CA (medium grey)
- **Text**: #2F3336 (dark grey, near-black)
- **Accent/CTA**: #6C8CAF (blue-grey)
- **Success**: #10b981 (green)
- **Warning**: #f59e0b (amber)
- **Danger**: #ef4444 (red)

## Data Flow

```
1. Camera → MediaPipe (WebView) → Hand Landmarks
2. Landmarks → WebRTC DataChannel → Backend
3. Backend → PyTorch Model → Text + Confidence
4. Text → Display on Screen (+ optional TTS)
5. User Speech/Text → Avatar Generator → Sign Animation
6. Avatar → Display on Caller's Screen
```

## Feature Vector Structure

**126 dimensions total**:
- Left hand: 21 landmarks × 2 coords (x,y) = 42 dims
- Right hand: 21 landmarks × 2 coords (x,y) = 42 dims
- Face: 21 landmarks × 2 coords (x,y) = 42 dims

## API Endpoints

### GET /
Health check endpoint

### POST /translate/sign
**Input**: Landmark coordinates (seq, ts, left, right, face)
**Output**: Translated text + confidence + tokens

### POST /avatar/generate
**Input**: Text + style preference
**Output**: Video URL + duration + status

### POST /tts
**Input**: Text + voice preference
**Output**: Audio URL + duration + status

### WebSocket /ws/{client_id}
WebRTC signaling for offer/answer/ICE exchange

## Getting Started

### Backend Setup

```bash
cd signvrse-backend

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run server
python server_fastapi.py

# Test API
./test_api.sh
```

Server runs on: http://localhost:8000
API docs: http://localhost:8000/docs

### Mobile App Setup

```bash
cd signvrse-mobile

# Install dependencies
npm install

# Update server URLs in App.tsx
# SIGNALING_SERVER = 'ws://YOUR_SERVER_IP:8000'
# API_SERVER = 'http://YOUR_SERVER_IP:8000'

# Run on iOS (Mac only)
npm run ios

# Run on Android
npm run android

# Start Expo dev server
npm start
```

## Performance Targets

- **Sign→Text Latency**: <600ms (MVP), <350ms (production)
- **Avatar Generation**: <700ms per segment
- **Landmark Detection**: 30 FPS
- **WebSocket Latency**: <50ms
- **Data Transmission**: <50ms

## Current Status (MVP)

### ✅ Completed
- FastAPI backend with translation endpoints
- PyTorch toy model for sign recognition
- WebSocket signaling infrastructure
- React Native app with grey-themed UI
- MediaPipe Hands integration
- WebRTC data channel setup
- Real-time landmark streaming
- Translation display with confidence

### 🚧 In Progress
- End-to-end testing
- Performance optimization

### 📋 Planned
- Avatar rendering pipeline (mocap/parametric)
- TTS integration (Coqui/Google/AWS)
- Expanded vocabulary (500-1500 phrases)
- LSTM/Transformer model upgrade
- Multi-language support (ASL, BSL, KSL)
- Fingerspelling recognition
- Human interpreter fallback
- Call history and contacts
- Offline mode

## Testing

### Backend Testing
```bash
cd signvrse-backend

# Start server
python server_fastapi.py

# In another terminal, run tests
./test_api.sh

# Or test individual endpoints
curl -X POST http://localhost:8000/translate/sign \
  -H 'Content-Type: application/json' \
  -d '{"seq":1,"ts":1700000000000,"left":[],"right":[],"face":[]}'
```

### Mobile Testing
1. Start backend server
2. Update server URLs in App.tsx
3. Run mobile app on simulator/device
4. Grant camera permissions
5. Tap "Start Call"
6. Sign in front of camera
7. Verify translation appears

## Deployment

### Backend (Docker)
```bash
cd signvrse-backend
docker build -t signvrse-api .
docker run -p 8000:8000 signvrse-api
```

### Mobile (Production Build)
```bash
cd signvrse-mobile

# Prebuild native projects
npm run prebuild

# Build with EAS
eas build --platform ios
eas build --platform android
```

## Security & Privacy

- **No Video Storage**: Only landmark vectors stored (opt-in)
- **End-to-End Encryption**: WebRTC DTLS/SRTP
- **Explicit Consent**: Clear permission prompts
- **Data Minimization**: GDPR/HIPAA compliant
- **Right to Delete**: User data deletion on request

## Contributing

1. Fork the repository
2. Create feature branch
3. Make changes
4. Test thoroughly
5. Submit pull request

## License

MIT License - See LICENSE file for details

## Support

For issues, questions, or feedback:
- GitHub Issues: [repository URL]
- Email: support@signvrse.example
- Documentation: [docs URL]

---

**Built with ❤️ for the deaf and hard-of-hearing community**
