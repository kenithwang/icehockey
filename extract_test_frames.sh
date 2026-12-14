#!/bin/bash
# Usage: ./extract_test_frames.sh <video_file> [output_dir]
#
# Extracts test frames from an ice hockey game video for Gemini analysis validation.
# Samples frames at key moments and at regular intervals.

set -e

VIDEO="$1"
OUTPUT_DIR="${2:-./test_frames}"

if [ -z "$VIDEO" ]; then
    echo "Usage: $0 <video_file> [output_dir]"
    exit 1
fi

if [ ! -f "$VIDEO" ]; then
    echo "Error: File '$VIDEO' not found"
    exit 1
fi

mkdir -p "$OUTPUT_DIR"

# Get video duration
DURATION=$(ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1:nokey=1 "$VIDEO")
echo "Video duration: ${DURATION}s"

# Strategy: extract frames every 30 seconds for a broad sample
# This gives us ~120 frames for a 60-min game — enough to test Gemini's ability
echo "Extracting frames every 30 seconds..."
ffmpeg -y -i "$VIDEO" -vf "fps=1/30" -q:v 2 "$OUTPUT_DIR/frame_%04d.jpg" 2>/dev/null

# Also extract first 10 seconds at 2FPS (likely warmup or period start)
echo "Extracting first 10 seconds at 2FPS..."
mkdir -p "$OUTPUT_DIR/start"
ffmpeg -y -ss 0 -t 10 -i "$VIDEO" -vf "fps=2" -q:v 2 "$OUTPUT_DIR/start/frame_%04d.jpg" 2>/dev/null

# Count results
TOTAL=$(ls "$OUTPUT_DIR"/frame_*.jpg 2>/dev/null | wc -l)
START=$(ls "$OUTPUT_DIR"/start/frame_*.jpg 2>/dev/null | wc -l)
echo ""
echo "Done. Extracted:"
echo "  $TOTAL frames (every 30s) in $OUTPUT_DIR/"
echo "  $START frames (first 10s @ 2FPS) in $OUTPUT_DIR/start/"
echo ""
echo "Next step: run test_gemini_recognition.py to send these to Gemini"
