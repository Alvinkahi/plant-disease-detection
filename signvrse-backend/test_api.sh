#!/bin/bash

# Test script for Signvrse+ Translation API

API_URL="http://localhost:8000"

echo "========================================="
echo "Signvrse+ API Test Suite"
echo "========================================="
echo ""

# Test 1: Health Check
echo "Test 1: Health Check"
echo "-------------------"
curl -s "${API_URL}/" | python3 -m json.tool
echo -e "\n"

# Test 2: Sign Translation
echo "Test 2: Sign Translation"
echo "------------------------"
curl -s -X POST "${API_URL}/translate/sign" \
  -H 'Content-Type: application/json' \
  -d '{
    "seq": 1,
    "ts": 1700000000000,
    "left": [[
      {"x": 0.5, "y": 0.5, "z": 0},
      {"x": 0.51, "y": 0.52, "z": 0.01},
      {"x": 0.52, "y": 0.54, "z": 0.02}
    ]],
    "right": [[
      {"x": 0.6, "y": 0.4, "z": 0},
      {"x": 0.61, "y": 0.42, "z": 0.01}
    ]],
    "face": []
  }' | python3 -m json.tool
echo -e "\n"

# Test 3: Avatar Generation
echo "Test 3: Avatar Generation"
echo "-------------------------"
curl -s -X POST "${API_URL}/avatar/generate" \
  -H 'Content-Type: application/json' \
  -d '{
    "text": "How are you?",
    "style": "neutral"
  }' | python3 -m json.tool
echo -e "\n"

# Test 4: Text-to-Speech
echo "Test 4: Text-to-Speech"
echo "----------------------"
curl -s -X POST "${API_URL}/tts" \
  -H 'Content-Type: application/json' \
  -d '{
    "text": "I need help",
    "voice": "neutral"
  }' | python3 -m json.tool
echo -e "\n"

echo "========================================="
echo "All tests completed!"
echo "========================================="
