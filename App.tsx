// App.tsx (Expo / React Native + react-native-webview + react-native-webrtc)
import React, {useRef, useEffect, useState} from 'react';
import {SafeAreaView, View, Text, Button, StyleSheet} from 'react-native';
import {WebView} from 'react-native-webview';
import {RTCPeerConnection, RTCDataChannel} from 'react-native-webrtc';

const SIGNALING_SERVER = 'ws://YOUR_SERVER:3000';
const RTC_CONFIG = {iceServers: [{urls: ['stun:stun.l.google.com:19302']}]} as any;

export default function App() {
  const webviewRef = useRef(null);
  const pcRef = useRef<RTCPeerConnection | null>(null);
  const dcRef = useRef<RTCDataChannel | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const [connected, setConnected] = useState(false);

  useEffect(() => {
    // connect to signaling server for demo
    wsRef.current = new WebSocket(SIGNALING_SERVER);
    wsRef.current.onopen = () => console.log('WS open');
    wsRef.current.onmessage = (ev) => handleSignalMessage(ev.data);
    return () => { wsRef.current?.close(); };
  }, []);

  const handleSignalMessage = async (msg:string) => {
    const m = JSON.parse(msg);
    if (m.type === 'answer') {
      if (!pcRef.current) return;
      await pcRef.current.setRemoteDescription(m.answer);
      setConnected(true);
    }
    if (m.type === 'ice') {
      try { await pcRef.current?.addIceCandidate(m.candidate); } catch(e){console.warn(e)}
    }
  }

  const startPeer = async () => {
    const pc = new RTCPeerConnection(RTC_CONFIG);
    pcRef.current = pc;

    const dc = pc.createDataChannel('landmarks');
    dc.onopen = () => console.log('DC open');
    dc.onclose = () => console.log('DC closed');
    dcRef.current = dc;

    pc.onicecandidate = (ev:any) => {
      if (ev.candidate) {
        wsRef.current?.send(JSON.stringify({type:'ice', candidate: ev.candidate}));
      }
    };

    const offer = await pc.createOffer();
    await pc.setLocalDescription(offer);
    wsRef.current?.send(JSON.stringify({type:'offer', offer}));
  };

  // receive landmarks from WebView and forward to data channel
  const onWebviewMsg = (event:any) => {
    try {
      const payload = JSON.parse(event.nativeEvent.data);
      if (payload.type === 'landmarks') {
        const json = JSON.stringify({type:'landmarks', seq: payload.seq, ts: payload.ts, left: payload.left, right: payload.right, face: payload.face});
        if (dcRef.current && dcRef.current.readyState === 'open') {
          dcRef.current.send(json);
        }
      }
    } catch(e){console.warn('invalid msg', e)}
  };

  return (
    <SafeAreaView style={styles.container}>
      <View style={styles.header}><Text style={styles.title}>Signvrse+ Starter (grey theme)</Text></View>

      <WebView
        ref={webviewRef}
        originWhitelist={["*"]}
        source={{ html: HTML_MEDIAPIPE_PAGE }}
        onMessage={onWebviewMsg}
        style={styles.webview}
      />

      <View style={styles.controls}>
        <Button title={connected? 'Connected' : 'Start Peer'} onPress={startPeer} />
      </View>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  container: {flex:1, backgroundColor: '#F2F3F5'},
  header: {padding:12, backgroundColor:'#E6E9ED'},
  title: {fontSize:18, color:'#2F3336'},
  webview: {flex:1, margin:12, borderRadius:12, overflow:'hidden', backgroundColor:'#E6E9ED'},
  controls: {padding:12, backgroundColor:'#F2F3F5'}
});

const HTML_MEDIAPIPE_PAGE = `
<!doctype html>
<html>
  <head>
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <script src="https://cdn.jsdelivr.net/npm/@mediapipe/hands/hands.js"></script>
    <script src="https://cdn.jsdelivr.net/npm/@mediapipe/camera_utils/camera_utils.js"></script>
    <style>body{margin:0;background:#E6E9ED}</style>
  </head>
  <body>
    <video class="input_video" style="display:none"></video>
    <canvas id="output_canvas" width="640" height="480"></canvas>

    <script>
      const videoElement = document.querySelector('.input_video');
      const canvasElement = document.getElementById('output_canvas');
      const ctx = canvasElement.getContext('2d');
      let seq = 0;

      const hands = new Hands({locateFile: (file) => \`https://cdn.jsdelivr.net/npm/@mediapipe/hands/\${file}\`});
      hands.setOptions({maxNumHands:2, modelComplexity:1, minDetectionConfidence:0.6, minTrackingConfidence:0.6});

      hands.onResults((results) => {
        ctx.save(); ctx.clearRect(0,0,canvasElement.width, canvasElement.height);
        ctx.drawImage(results.image, 0, 0, canvasElement.width, canvasElement.height);
        const left = [], right = [], face = [];
        if (results.multiHandLandmarks && results.multiHandedness) {
          for (let i=0;i<results.multiHandLandmarks.length;i++){
            const lm = results.multiHandLandmarks[i];
            const label = results.multiHandedness[i].label; // 'Left' or 'Right'
            if (label === 'Left') left.push(lm);
            else right.push(lm);
          }
        }
        // send landmarks summary every frame
        const payload = {type:'landmarks', seq:seq++, ts:Date.now(), left, right, face};
        try { window.ReactNativeWebView.postMessage(JSON.stringify(payload)); } catch(e){ }
        ctx.restore();
      });

      const camera = new Camera(videoElement, {
        onFrame: async () => { await hands.send({image: videoElement}); },
        width: 640, height: 480
      });
      camera.start();
    </script>
  </body>
</html>
`;