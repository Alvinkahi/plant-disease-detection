# Signvrse+ Mobile App

React Native mobile application for real-time sign language interpretation with grey-themed UI.

## Features

- **Real-time Hand Tracking**: MediaPipe Hands integration via WebView
- **Sign Language Recognition**: Live translation of signs to text
- **WebRTC Communication**: Peer-to-peer data channels for low-latency streaming
- **Grey Theme UI**: Modern, accessible interface (#F2F3F5 palette)
- **Confidence Indicators**: Visual feedback on translation accuracy

## Prerequisites

- Node.js 18+ and npm/yarn
- Expo CLI: `npm install -g expo-cli`
- iOS: Xcode 14+ and CocoaPods
- Android: Android Studio with SDK 33+

## Quick Start

### Installation

```bash
# Install dependencies
npm install

# For iOS (Mac only)
cd ios && pod install && cd ..
```

### Configuration

Before running, update the server URLs in `App.tsx`:

```typescript
const SIGNALING_SERVER = 'ws://YOUR_SERVER_IP:8000';
const API_SERVER = 'http://YOUR_SERVER_IP:8000';
```

Replace `YOUR_SERVER_IP` with your backend server's IP address.

### Run Development

```bash
# Start Expo dev server
npm start

# Run on iOS simulator (Mac only)
npm run ios

# Run on Android emulator
npm run android

# Run on physical device
# Scan QR code with Expo Go app (note: WebRTC requires custom dev client)
```

### Build for Production

```bash
# Prebuild native projects
npm run prebuild

# Build iOS (requires Apple Developer account)
eas build --platform ios

# Build Android
eas build --platform android
```

## Project Structure

```
signvrse-mobile/
├── App.tsx              # Main application component
├── package.json         # Dependencies and scripts
├── app.json            # Expo configuration
├── tsconfig.json       # TypeScript configuration
└── README.md           # This file
```

## Key Components

### App.tsx
Main application with:
- WebView integration for MediaPipe Hands
- WebRTC peer connection setup
- Grey-themed UI components
- Real-time translation display

### MediaPipe Integration
Embedded HTML in WebView that:
- Captures camera feed
- Runs MediaPipe Hands model
- Extracts hand landmarks
- Sends data to React Native via postMessage

### WebRTC Data Channel
- Streams landmarks to backend
- Low-latency communication
- Automatic reconnection

## UI Theme

### Color Palette
- **Background**: #F2F3F5 (light grey)
- **Cards**: #E6E9ED (medium grey)
- **Primary UI**: #BFC4CA (grey)
- **Text**: #2F3336 (dark grey)
- **Accent**: #6C8CAF (blue-grey)
- **Success**: #10b981 (green)
- **Warning**: #f59e0b (amber)
- **Danger**: #ef4444 (red)

### Components
- **Header**: App title + live status badge
- **Camera View**: Full-screen WebView with MediaPipe
- **Confidence Badge**: Top-right overlay showing accuracy
- **Translation Display**: Card showing recognized text
- **Controls**: Start/End call buttons
- **Footer**: Connection status

## Permissions

### iOS (Info.plist)
- `NSCameraUsageDescription`: Camera access for sign capture
- `NSMicrophoneUsageDescription`: Microphone for audio calls

### Android (AndroidManifest.xml)
- `CAMERA`: Camera access
- `RECORD_AUDIO`: Microphone access
- `INTERNET`: Network communication
- `ACCESS_NETWORK_STATE`: Connection monitoring

## Performance

### Targets
- **Landmark Detection**: 30 FPS
- **Data Transmission**: <50ms latency
- **Translation Display**: <600ms end-to-end

### Optimization
- Throttled landmark sending (100ms intervals)
- Efficient WebView communication
- Minimal re-renders with React hooks

## Troubleshooting

### Camera Not Working
1. Check permissions in device settings
2. Ensure HTTPS or localhost for MediaPipe
3. Try restarting the app

### WebRTC Connection Failed
1. Verify backend server is running
2. Check firewall settings
3. Ensure correct server IP in configuration
4. Test WebSocket connection separately

### Translation Not Showing
1. Verify API server is accessible
2. Check network connectivity
3. Review console logs for errors
4. Test API endpoint with curl

## Development Tips

### Testing on Physical Device
1. Ensure device and computer on same network
2. Use computer's local IP (not localhost)
3. For iOS: Trust developer certificate in Settings
4. For Android: Enable USB debugging

### Debugging
```bash
# View logs
npx react-native log-ios
npx react-native log-android

# Debug WebView
# iOS: Safari > Develop > Simulator
# Android: Chrome > chrome://inspect
```

## Next Steps

- [ ] Add avatar display for text-to-sign
- [ ] Implement TTS for hearing users
- [ ] Add call history and contacts
- [ ] Support multiple sign languages
- [ ] Offline mode with cached models
- [ ] Accessibility improvements

## License

MIT License - See LICENSE file for details
