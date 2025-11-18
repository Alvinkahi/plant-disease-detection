// App.tsx - Signvrse+ Mobile Application
import React, { useRef, useEffect, useState } from 'react';
import {
  SafeAreaView,
  View,
  Text,
  TouchableOpacity,
  StyleSheet,
  StatusBar,
  Alert,
  ActivityIndicator,
} from 'react-native';
import { WebView } from 'react-native-webview';
import {
  RTCPeerConnection,
  RTCDataChannel,
  RTCSessionDescription,
  RTCIceCandidate,
  mediaDevices,
} from 'react-native-webrtc';

// Configuration
const SIGNALING_SERVER = 'ws://YOUR_SERVER_IP:8000';
const API_SERVER = 'http://YOUR_SERVER_IP:8000';
const RTC_CONFIG = {
  iceServers: [
    { urls: 'stun:stun.l.google.com:19302' },
    { urls: 'stun:stun1.l.google.com:19302' },
  ],
};

// Grey theme colors
const COLORS = {
  background: '#F2F3F5',
  card: '#E6E9ED',
  primary: '#BFC4CA',
  text: '#2F3336',
  accent: '#6C8CAF',
  success: '#10b981',
  warning: '#f59e0b',
  danger: '#ef4444',
};

export default function App() {
  const webviewRef = useRef<WebView>(null);
  const pcRef = useRef<RTCPeerConnection | null>(null);
  const dcRef = useRef<RTCDataChannel | null>(null);
  const wsRef = useRef<WebSocket | null>(null);

  const [connected, setConnected] = useState(false);
  const [translatedText, setTranslatedText] = useState('');
  const [confidence, setConfidence] = useState(0);
  const [isProcessing, setIsProcessing] = useState(false);
  const [callActive, setCallActive] = useState(false);

  useEffect(() => {
    // Initialize WebSocket connection
    initializeWebSocket();

    return () => {
      cleanup();
    };
  }, []);

  const initializeWebSocket = () => {
    try {
      const clientId = `client_${Date.now()}`;
      wsRef.current = new WebSocket(`${SIGNALING_SERVER}/ws/${clientId}`);

      wsRef.current.onopen = () => {
        console.log('WebSocket connected');
      };

      wsRef.current.onmessage = (event) => {
        handleSignalMessage(event.data);
      };

      wsRef.current.onerror = (error) => {
        console.error('WebSocket error:', error);
        Alert.alert('Connection Error', 'Failed to connect to signaling server');
      };

      wsRef.current.onclose = () => {
        console.log('WebSocket disconnected');
        setConnected(false);
      };
    } catch (error) {
      console.error('Failed to initialize WebSocket:', error);
    }
  };

  const handleSignalMessage = async (data: string) => {
    try {
      const message = JSON.parse(data);

      if (message.type === 'answer' && pcRef.current) {
        await pcRef.current.setRemoteDescription(
          new RTCSessionDescription(message.answer)
        );
        setConnected(true);
      } else if (message.type === 'ice' && pcRef.current) {
        await pcRef.current.addIceCandidate(new RTCIceCandidate(message.candidate));
      }
    } catch (error) {
      console.error('Error handling signal message:', error);
    }
  };

  const startCall = async () => {
    try {
      setIsProcessing(true);

      // Create peer connection
      const pc = new RTCPeerConnection(RTC_CONFIG);
      pcRef.current = pc;

      // Create data channel for landmarks
      const dc = pc.createDataChannel('landmarks', {
        ordered: true,
        maxRetransmits: 0,
      });

      dc.onopen = () => {
        console.log('Data channel opened');
        setCallActive(true);
      };

      dc.onclose = () => {
        console.log('Data channel closed');
        setCallActive(false);
      };

      dc.onerror = (error) => {
        console.error('Data channel error:', error);
      };

      dcRef.current = dc;

      // Handle ICE candidates
      pc.onicecandidate = (event) => {
        if (event.candidate && wsRef.current?.readyState === WebSocket.OPEN) {
          wsRef.current.send(
            JSON.stringify({
              type: 'ice',
              candidate: event.candidate,
            })
          );
        }
      };

      // Create and send offer
      const offer = await pc.createOffer();
      await pc.setLocalDescription(offer);

      if (wsRef.current?.readyState === WebSocket.OPEN) {
        wsRef.current.send(
          JSON.stringify({
            type: 'offer',
            offer: pc.localDescription,
          })
        );
      }

      setIsProcessing(false);
    } catch (error) {
      console.error('Error starting call:', error);
      Alert.alert('Call Error', 'Failed to start call');
      setIsProcessing(false);
    }
  };

  const endCall = () => {
    cleanup();
    setCallActive(false);
    setConnected(false);
    setTranslatedText('');
    setConfidence(0);
  };

  const cleanup = () => {
    if (dcRef.current) {
      dcRef.current.close();
      dcRef.current = null;
    }
    if (pcRef.current) {
      pcRef.current.close();
      pcRef.current = null;
    }
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
  };

  const onWebViewMessage = async (event: any) => {
    try {
      const payload = JSON.parse(event.nativeEvent.data);

      if (payload.type === 'landmarks') {
        // Send landmarks through data channel
        if (dcRef.current?.readyState === 'open') {
          dcRef.current.send(JSON.stringify(payload));
        }

        // Also send to translation API for immediate feedback
        await translateLandmarks(payload);
      }
    } catch (error) {
      console.warn('Error processing WebView message:', error);
    }
  };

  const translateLandmarks = async (landmarks: any) => {
    try {
      const response = await fetch(`${API_SERVER}/translate/sign`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(landmarks),
      });

      if (response.ok) {
        const result = await response.json();
        setTranslatedText(result.text);
        setConfidence(result.confidence);
      }
    } catch (error) {
      console.error('Translation error:', error);
    }
  };

  const getConfidenceColor = () => {
    if (confidence >= 0.8) return COLORS.success;
    if (confidence >= 0.5) return COLORS.warning;
    return COLORS.danger;
  };

  return (
    <SafeAreaView style={styles.container}>
      <StatusBar barStyle="dark-content" backgroundColor={COLORS.background} />

      {/* Header */}
      <View style={styles.header}>
        <Text style={styles.title}>Signvrse+</Text>
        {callActive && (
          <View style={[styles.statusBadge, { backgroundColor: COLORS.success }]}>
            <Text style={styles.statusText}>● LIVE</Text>
          </View>
        )}
      </View>

      {/* Camera/MediaPipe WebView */}
      <View style={styles.cameraContainer}>
        <WebView
          ref={webviewRef}
          originWhitelist={['*']}
          source={{ html: MEDIAPIPE_HTML }}
          onMessage={onWebViewMessage}
          style={styles.webview}
          javaScriptEnabled={true}
          domStorageEnabled={true}
          mediaPlaybackRequiresUserAction={false}
        />

        {/* Confidence Badge */}
        {callActive && confidence > 0 && (
          <View style={[styles.confidenceBadge, { backgroundColor: getConfidenceColor() }]}>
            <Text style={styles.confidenceText}>
              {Math.round(confidence * 100)}%
            </Text>
          </View>
        )}
      </View>

      {/* Translation Display */}
      {translatedText && (
        <View style={styles.translationContainer}>
          <Text style={styles.translationLabel}>Translated:</Text>
          <Text style={styles.translationText}>{translatedText}</Text>
        </View>
      )}

      {/* Controls */}
      <View style={styles.controls}>
        {!callActive ? (
          <TouchableOpacity
            style={[styles.button, styles.startButton]}
            onPress={startCall}
            disabled={isProcessing}
          >
            {isProcessing ? (
              <ActivityIndicator color="#fff" />
            ) : (
              <Text style={styles.buttonText}>Start Call</Text>
            )}
          </TouchableOpacity>
        ) : (
          <TouchableOpacity
            style={[styles.button, styles.endButton]}
            onPress={endCall}
          >
            <Text style={styles.buttonText}>End Call</Text>
          </TouchableOpacity>
        )}
      </View>

      {/* Connection Status */}
      <View style={styles.footer}>
        <Text style={styles.footerText}>
          {connected ? '🟢 Connected' : '🔴 Disconnected'}
        </Text>
      </View>
    </SafeAreaView>
  );
}

// MediaPipe HTML for WebView
const MEDIAPIPE_HTML = `
<!DOCTYPE html>
<html>
<head>
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <script src="https://cdn.jsdelivr.net/npm/@mediapipe/hands/hands.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/@mediapipe/camera_utils/camera_utils.js"></script>
  <style>
    body {
      margin: 0;
      padding: 0;
      background: #E6E9ED;
      overflow: hidden;
    }
    #output_canvas {
      width: 100%;
      height: 100%;
      object-fit: cover;
    }
    .input_video {
      display: none;
    }
  </style>
</head>
<body>
  <video class="input_video"></video>
  <canvas id="output_canvas"></canvas>

  <script>
    const videoElement = document.querySelector('.input_video');
    const canvasElement = document.getElementById('output_canvas');
    const ctx = canvasElement.getContext('2d');
    let seq = 0;
    let lastSendTime = 0;
    const SEND_INTERVAL = 100; // Send every 100ms

    // Set canvas size
    canvasElement.width = 640;
    canvasElement.height = 480;

    // Initialize MediaPipe Hands
    const hands = new Hands({
      locateFile: (file) => \`https://cdn.jsdelivr.net/npm/@mediapipe/hands/\${file}\`
    });

    hands.setOptions({
      maxNumHands: 2,
      modelComplexity: 1,
      minDetectionConfidence: 0.6,
      minTrackingConfidence: 0.6
    });

    hands.onResults((results) => {
      // Draw results
      ctx.save();
      ctx.clearRect(0, 0, canvasElement.width, canvasElement.height);
      ctx.drawImage(results.image, 0, 0, canvasElement.width, canvasElement.height);

      // Draw hand landmarks
      if (results.multiHandLandmarks) {
        for (const landmarks of results.multiHandLandmarks) {
          drawConnectors(ctx, landmarks, HAND_CONNECTIONS, {color: '#6C8CAF', lineWidth: 2});
          drawLandmarks(ctx, landmarks, {color: '#2F3336', lineWidth: 1, radius: 3});
        }
      }

      ctx.restore();

      // Throttle sending
      const now = Date.now();
      if (now - lastSendTime < SEND_INTERVAL) return;
      lastSendTime = now;

      // Extract landmarks
      const left = [];
      const right = [];
      const face = [];

      if (results.multiHandLandmarks && results.multiHandedness) {
        for (let i = 0; i < results.multiHandLandmarks.length; i++) {
          const landmarks = results.multiHandLandmarks[i];
          const label = results.multiHandedness[i].label;
          
          if (label === 'Left') {
            left.push(landmarks);
          } else {
            right.push(landmarks);
          }
        }
      }

      // Send to React Native
      const payload = {
        type: 'landmarks',
        seq: seq++,
        ts: now,
        left,
        right,
        face
      };

      try {
        window.ReactNativeWebView.postMessage(JSON.stringify(payload));
      } catch (e) {
        console.error('Failed to send message:', e);
      }
    });

    // Helper functions for drawing
    const HAND_CONNECTIONS = [
      [0,1],[1,2],[2,3],[3,4],
      [0,5],[5,6],[6,7],[7,8],
      [5,9],[9,10],[10,11],[11,12],
      [9,13],[13,14],[14,15],[15,16],
      [13,17],[17,18],[18,19],[19,20],[0,17]
    ];

    function drawConnectors(ctx, landmarks, connections, style) {
      ctx.strokeStyle = style.color;
      ctx.lineWidth = style.lineWidth;
      for (const [start, end] of connections) {
        ctx.beginPath();
        ctx.moveTo(landmarks[start].x * canvasElement.width, landmarks[start].y * canvasElement.height);
        ctx.lineTo(landmarks[end].x * canvasElement.width, landmarks[end].y * canvasElement.height);
        ctx.stroke();
      }
    }

    function drawLandmarks(ctx, landmarks, style) {
      ctx.fillStyle = style.color;
      for (const landmark of landmarks) {
        ctx.beginPath();
        ctx.arc(
          landmark.x * canvasElement.width,
          landmark.y * canvasElement.height,
          style.radius,
          0,
          2 * Math.PI
        );
        ctx.fill();
      }
    }

    // Start camera
    const camera = new Camera(videoElement, {
      onFrame: async () => {
        await hands.send({ image: videoElement });
      },
      width: 640,
      height: 480
    });

    camera.start().catch(err => {
      console.error('Camera error:', err);
      alert('Failed to start camera. Please check permissions.');
    });
  </script>
</body>
</html>
`;

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: COLORS.background,
  },
  header: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    padding: 16,
    backgroundColor: COLORS.card,
    borderBottomWidth: 1,
    borderBottomColor: COLORS.primary,
  },
  title: {
    fontSize: 24,
    fontWeight: 'bold',
    color: COLORS.text,
  },
  statusBadge: {
    paddingHorizontal: 12,
    paddingVertical: 6,
    borderRadius: 12,
  },
  statusText: {
    color: '#fff',
    fontSize: 12,
    fontWeight: 'bold',
  },
  cameraContainer: {
    flex: 1,
    margin: 16,
    borderRadius: 16,
    overflow: 'hidden',
    backgroundColor: COLORS.card,
    position: 'relative',
  },
  webview: {
    flex: 1,
    backgroundColor: COLORS.card,
  },
  confidenceBadge: {
    position: 'absolute',
    top: 16,
    right: 16,
    paddingHorizontal: 16,
    paddingVertical: 8,
    borderRadius: 20,
    shadowColor: '#000',
    shadowOffset: { width: 0, height: 2 },
    shadowOpacity: 0.25,
    shadowRadius: 3.84,
    elevation: 5,
  },
  confidenceText: {
    color: '#fff',
    fontSize: 16,
    fontWeight: 'bold',
  },
  translationContainer: {
    margin: 16,
    padding: 16,
    backgroundColor: COLORS.card,
    borderRadius: 12,
    borderLeftWidth: 4,
    borderLeftColor: COLORS.accent,
  },
  translationLabel: {
    fontSize: 12,
    color: COLORS.primary,
    marginBottom: 4,
    fontWeight: '600',
  },
  translationText: {
    fontSize: 20,
    color: COLORS.text,
    fontWeight: 'bold',
  },
  controls: {
    padding: 16,
    gap: 12,
  },
  button: {
    paddingVertical: 16,
    borderRadius: 12,
    alignItems: 'center',
    justifyContent: 'center',
    shadowColor: '#000',
    shadowOffset: { width: 0, height: 2 },
    shadowOpacity: 0.1,
    shadowRadius: 3.84,
    elevation: 3,
  },
  startButton: {
    backgroundColor: COLORS.accent,
  },
  endButton: {
    backgroundColor: COLORS.danger,
  },
  buttonText: {
    color: '#fff',
    fontSize: 18,
    fontWeight: 'bold',
  },
  footer: {
    padding: 12,
    alignItems: 'center',
    backgroundColor: COLORS.card,
  },
  footerText: {
    fontSize: 14,
    color: COLORS.text,
  },
});
