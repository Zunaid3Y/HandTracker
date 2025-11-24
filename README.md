# HandTracker AR HUD

Iron Man–style hand-tracking HUD that reacts to your gestures in real time: open hand, pinch, and fist each swap the entire visual theme, animate power meters, and add holographic overlays on your webcam feed.

## Try it in 3 minutes
1) Use Python 3.10–3.12 for MediaPipe support (3.13 currently lacks wheels).  
2) Install deps:  
   ```bash
   python3 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```  
3) Run it:  
   ```bash
   python hand_ar_ui.py
   ```  
4) Face the camera, raise a hand, and press `ESC` to exit.

## Gestures and what you’ll see
| Gesture | Visual theme & behavior |
| --- | --- |
| OPEN | Cyan/magenta palette, reactor rings on the palm, smooth scan arc. |
| PINCH | Green/cyan palette, animated hologram rings around the pinch point, crosshair lock-on. |
| FIST | Red/orange palette, faster scan arc, power meter surges. |
| No hand | Neutral HUD hint with low-power styling. |

## How it works (talk track)
- Captures webcam frames with OpenCV, flips to mirror view for natural interaction.
- Runs MediaPipe Hands to get 21 landmarks; converts normalized coords to pixels.
- Lightweight heuristic classifies `OPEN`, `PINCH`, `FIST`, or `NO HAND` based on fingertip distances.
- Gesture drives a color theme (accent/secondary/power/tint) and HUD state (bars, arcs, hologram rings).
- Renders overlays directly with OpenCV: concentric palm reactor, animated scan arc, fingertip links, floating stats panel.

## Repo map
- `hand_ar_ui.py` — main app; gesture detection + Iron Man HUD renderer.
- `requirements.txt` — pinned deps, split for Python versions (use <3.13 for MediaPipe).

## Tuning ideas
- Theme: edit `self.themes` in `hand_ar_ui.py` to swap colors, opacity, or add new gestures.
- Sensitivity: adjust pinch distance (`<35` px) or fist distance threshold (`<80` px) in `_classify_gesture`.
- HUD density: tweak radii, bar lengths, or add new overlays in `_draw_ironman_hand_hud`.

## Troubleshooting
- Mediapipe wheel errors on install: switch to Python 3.12/3.11/3.10.
- Blank window or “Could not open webcam.”: ensure another app isn’t using the camera and the correct device is index `0`.
- Low FPS: reduce overlay complexity (fewer circles/lines) or lower camera resolution in `cv2.VideoCapture`.

## Interview-friendly talking points
- Why the heuristic: fast, zero-ML classification keeps latency low; easy to explain and tweak live.
- Visual system: gesture-driven themes make the demo immediately show “state,” not just detection lines.
- Extensibility: swap in a proper gesture model, add multi-hand support (`max_hands`), or stream frames to a web UI.
- Demo script: “Here’s my hand → pinch for lock-on → fist to boost power → open to return to cruise mode.”
