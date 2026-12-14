"""
Test Gemini's recognition ability on ice hockey game frames.

Usage:
    python test_gemini_recognition.py --frames-dir ./test_frames --api-key YOUR_KEY

Sends batches of frames to Gemini and saves raw responses for human review.
"""

import argparse
import json
import os
from pathlib import Path
from google import genai
from google.genai import types


PROMPT_RINK_OVERVIEW = """Look at this ice hockey game frame from a single fixed camera covering the full rink.

Answer these questions:
1. Can you see the rink markings? Identify: center circle, blue lines, red line, faceoff circles/dots.
2. How many players can you count on each team? Describe the two teams' jersey colors.
3. Is there a faceoff happening? If yes, which faceoff dot/circle is it at?
4. Which zone is the puck/play in? (attack zone, defense zone, neutral zone)
5. Can you identify any individual player features? For each visible player, list what you can see:
   - Jersey number (if readable)
   - Helmet color
   - Gloves color
   - Any other distinguishing features

Output as JSON:
{
  "rink_markings_visible": {"center_circle": bool, "blue_lines": bool, "red_line": bool, "faceoff_dots": bool},
  "teams": [
    {"jersey_color": "...", "player_count": int}
  ],
  "faceoff": {"happening": bool, "location": "center|home_left|home_right|away_left|away_right|unknown"},
  "zone": "home_attack|away_attack|neutral|unclear",
  "players_identified": [
    {
      "team_color": "...",
      "jersey_number": {"value": int_or_null, "readable": bool},
      "helmet_color": "...",
      "gloves_color": "...",
      "other_features": "..."
    }
  ],
  "confidence_notes": "any uncertainties or issues with the image quality"
}
"""

PROMPT_PLAYER_DETAIL = """Look at this ice hockey game frame carefully. Focus on identifying individual players.

For EACH player visible in the frame, describe:
1. Team (by jersey color)
2. Jersey number (if you can read it, even partially)
3. Helmet color/style
4. Gloves color
5. Pants/breezers color
6. Shin guard color (if visible)
7. Stick details (blade color, shaft color)
8. Body type (relative to other players: tall/short, slim/stocky)
9. Current action (skating, standing, shooting, etc.)

Output as JSON array. Be honest about what you can and cannot see — mark unreadable fields as null.
"""

PROMPT_EVENT_DETECTION = """Look at these consecutive frames from an ice hockey game (single fixed camera, full rink view).

Based on what you see:
1. Is there a faceoff happening? Where on the ice?
2. Are the players actively playing or is there a stoppage?
3. How many skaters (not goalies) does each team have on the ice?
4. Is there anything notable happening? (goal celebration, penalty, fight, etc.)

Output as JSON:
{
  "game_state": "active_play|faceoff|stoppage|celebration|other",
  "faceoff_location": "center|home_left|home_right|away_left|away_right|none",
  "player_count": {"team_a_color": "...", "team_a_count": int, "team_b_color": "...", "team_b_count": int},
  "notable_events": "description or null",
  "zone": "home_attack|away_attack|neutral|unclear"
}
"""


def send_to_gemini(client: genai.Client, model: str, image_paths: list[Path], prompt: str) -> dict:
    """Send images + prompt to Gemini, return parsed response"""
    contents = []
    for path in image_paths:
        with open(path, "rb") as f:
            image_data = f.read()
        contents.append(types.Part.from_bytes(data=image_data, mime_type="image/jpeg"))
    contents.append(prompt)

    response = client.models.generate_content(model=model, contents=contents)
    text = response.text.strip()

    # Try to parse JSON from response
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()

    try:
        return {"parsed": json.loads(text), "raw": response.text}
    except json.JSONDecodeError:
        return {"parsed": None, "raw": response.text}


def main():
    parser = argparse.ArgumentParser(description="Test Gemini recognition on hockey frames")
    parser.add_argument("--frames-dir", required=True, help="Directory with extracted frames")
    parser.add_argument("--api-key", default=os.environ.get("GEMINI_API_KEY"), help="Gemini API key")
    parser.add_argument("--model", default="gemini-3-flash-preview", help="Gemini model name")
    parser.add_argument("--output", default="./gemini_test_results.json", help="Output file for results")
    parser.add_argument("--max-frames", type=int, default=10, help="Max frames to test (to control cost)")
    parser.add_argument("--test", choices=["overview", "players", "events", "all"], default="all",
                        help="Which test to run")

    args = parser.parse_args()

    if not args.api_key:
        print("Error: provide --api-key or set GEMINI_API_KEY environment variable")
        return

    client = genai.Client(api_key=args.api_key)
    frames_dir = Path(args.frames_dir)

    # Collect frames
    frames = sorted(frames_dir.glob("frame_*.jpg"))[:args.max_frames]
    if not frames:
        print(f"No frames found in {frames_dir}")
        return

    print(f"Found {len(frames)} frames to test")
    results = {"frames_tested": len(frames), "tests": []}

    for i, frame in enumerate(frames):
        print(f"\n--- Frame {i+1}/{len(frames)}: {frame.name} ---")
        frame_results = {"frame": frame.name, "tests": {}}

        if args.test in ("overview", "all"):
            print("  Testing: rink overview recognition...")
            result = send_to_gemini(client, args.model, [frame], PROMPT_RINK_OVERVIEW)
            frame_results["tests"]["overview"] = result
            if result["parsed"]:
                p = result["parsed"]
                teams = p.get("teams", [])
                team_str = ", ".join(f"{t.get('jersey_color','?')}:{t.get('player_count','?')}" for t in teams)
                print(f"    Teams: {team_str}")
                print(f"    Zone: {p.get('zone', '?')}")
                print(f"    Faceoff: {p.get('faceoff', {}).get('happening', '?')}")
                players = p.get("players_identified", [])
                readable = sum(1 for pl in players if pl.get("jersey_number", {}).get("readable"))
                print(f"    Players identified: {len(players)}, numbers readable: {readable}")
            else:
                print(f"    Raw: {result['raw'][:200]}")

        if args.test in ("players", "all"):
            print("  Testing: player detail recognition...")
            result = send_to_gemini(client, args.model, [frame], PROMPT_PLAYER_DETAIL)
            frame_results["tests"]["players"] = result
            if result["parsed"]:
                players = result["parsed"] if isinstance(result["parsed"], list) else result["parsed"].get("players", [])
                print(f"    Players found: {len(players)}")
                for pl in players[:3]:  # show first 3
                    num = pl.get("jersey_number")
                    print(f"      - #{num} | helmet:{pl.get('helmet_color','?')} gloves:{pl.get('gloves_color','?')}")
            else:
                print(f"    Raw: {result['raw'][:200]}")

        if args.test in ("events", "all"):
            print("  Testing: event detection...")
            result = send_to_gemini(client, args.model, [frame], PROMPT_EVENT_DETECTION)
            frame_results["tests"]["events"] = result
            if result["parsed"]:
                p = result["parsed"]
                print(f"    State: {p.get('game_state', '?')}")
                print(f"    Player count: {p.get('player_count', '?')}")
                if p.get("notable_events"):
                    print(f"    Notable: {p['notable_events']}")
            else:
                print(f"    Raw: {result['raw'][:200]}")

        results["tests"].append(frame_results)

    # Save results
    output_path = Path(args.output)
    output_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n\nResults saved to {output_path}")
    print("Review the JSON to assess Gemini's recognition accuracy on your video.")


if __name__ == "__main__":
    main()
