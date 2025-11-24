import cv2
import mediapipe as mp
import numpy as np


class HandARUI:
    def __init__(self, max_hands=1):
        # MediaPipe setup
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7,
        )

        # OpenCV video capture
        self.cap = cv2.VideoCapture(0)

        # Gesture-based colour themes (BGR)
        self.themes = {
            "OPEN": {
                "accent": (0, 255, 255),        # cyan
                "secondary": (255, 0, 150),     # magenta
                "power": (0, 140, 255),         # orange
                "panel_bg": (10, 10, 40),
                "tint_color": (20, 10, 40),
                "tint_alpha": 0.18,
            },
            "PINCH": {
                "accent": (0, 255, 0),          # green
                "secondary": (0, 255, 255),     # cyan
                "power": (255, 255, 0),         # yellow
                "panel_bg": (10, 40, 10),
                "tint_color": (20, 50, 20),
                "tint_alpha": 0.22,
            },
            "FIST": {
                "accent": (0, 0, 255),          # red
                "secondary": (0, 140, 255),     # orange
                "power": (0, 0, 200),           # deep red
                "panel_bg": (30, 10, 10),
                "tint_color": (40, 15, 15),
                "tint_alpha": 0.25,
            },
            "NO HAND": {
                "accent": (200, 200, 200),
                "secondary": (150, 150, 150),
                "power": (120, 120, 120),
                "panel_bg": (15, 15, 15),
                "tint_color": (25, 25, 25),
                "tint_alpha": 0.12,
            },
            "UNKNOWN": {
                "accent": (255, 255, 255),
                "secondary": (150, 150, 255),
                "power": (200, 200, 200),
                "panel_bg": (20, 20, 35),
                "tint_color": (25, 25, 45),
                "tint_alpha": 0.15,
            },
        }

        self.text_color = (255, 255, 255)

    def _get_landmarks_xy(self, frame, hand_landmarks):
        """Convert normalised landmarks (0–1) to pixel coordinates."""
        h, w, _ = frame.shape
        points = {}
        for idx, lm in enumerate(hand_landmarks.landmark):
            px = int(lm.x * w)
            py = int(lm.y * h)
            points[idx] = (px, py)
        return points

    def _classify_gesture(self, pts):
        """
        Simple rules:
        - PINCH if thumb tip close to index tip
        - FIST if fingertips close to wrist
        - else OPEN
        """
        WRIST = 0
        THUMB_TIP = 4
        INDEX_TIP = 8
        MIDDLE_TIP = 12
        RING_TIP = 16
        PINKY_TIP = 20

        if WRIST not in pts:
            return "NO HAND" if not pts else "UNKNOWN"

        wrist = np.array(pts[WRIST], dtype=float)

        # Pinch
        if THUMB_TIP in pts and INDEX_TIP in pts:
            thumb = np.array(pts[THUMB_TIP], dtype=float)
            index = np.array(pts[INDEX_TIP], dtype=float)
            pinch_dist = np.linalg.norm(thumb - index)
            if pinch_dist < 35:
                return "PINCH"

        # Fist vs open
        tip_ids = [INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]
        dists = []
        for tid in tip_ids:
            if tid in pts:
                tip = np.array(pts[tid], dtype=float)
                dists.append(np.linalg.norm(tip - wrist))

        if not dists:
            return "UNKNOWN"

        avg_dist = np.mean(dists)
        if avg_dist < 80:
            return "FIST"
        else:
            return "OPEN"

    def _draw_ironman_hand_hud(self, frame, pts, gesture, theme):
        """
        Draw Iron Man–style visuals directly on the hand.
        Gesture changes the whole colour theme.
        PINCH adds extra hologram circles.
        """
        h, w, _ = frame.shape

        accent = theme["accent"]
        secondary = theme["secondary"]
        power = theme["power"]
        panel_bg = theme["panel_bg"]
        tint_color = theme["tint_color"]
        tint_alpha = theme["tint_alpha"]

        # === Global holographic tint depending on theme ===
        holo = frame.copy()
        cv2.rectangle(holo, (0, 0), (w, h), tint_color, -1)
        frame[:] = cv2.addWeighted(holo, tint_alpha, frame, 1 - tint_alpha, 0)

        if not pts:
            # When no hand, show a subtle central HUD
            cv2.putText(
                frame,
                "NO HAND DETECTED",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                accent,
                2,
            )
            return

        # Estimate palm centre as average of a few landmarks
        palm_ids = [0, 1, 5, 9, 13, 17]  # wrist + MCP joints
        palm_points = [pts[i] for i in palm_ids if i in pts]
        if not palm_points:
            return

        palm_center = np.mean(np.array(palm_points, dtype=float), axis=0)
        cx, cy = int(palm_center[0]), int(palm_center[1])

        # ==== 1) Concentric reactor-style circles on palm ====
        radii = [30, 45, 60]
        circle_colors = [accent, secondary, power]
        for r, col in zip(radii, circle_colors):
            cv2.circle(frame, (cx, cy), r, col, 2)

        # Inner filled core (glow)
        cv2.circle(frame, (cx, cy), 18, accent, -1)
        cv2.circle(frame, (cx, cy), 12, (255, 255, 255), -1)

        # Glow overlay
        glow_overlay = frame.copy()
        cv2.circle(glow_overlay, (cx, cy), 45, accent, -1)
        frame[:] = cv2.addWeighted(glow_overlay, 0.2, frame, 0.8, 0)

        # ==== 2) Animated scanning arc around palm ====
        t = cv2.getTickCount() / cv2.getTickFrequency()
        angle_speed = 120 if gesture != "FIST" else 200  # faster on FIST
        angle_start = int((t * angle_speed) % 360)
        angle_end = angle_start + 80
        arc_points = []
        R = 72
        for ang in range(angle_start, angle_end, 4):
            rad = np.deg2rad(ang)
            x = int(cx + R * np.cos(rad))
            y = int(cy + R * np.sin(rad))
            arc_points.append((x, y))
        if len(arc_points) > 1:
            cv2.polylines(frame, [np.array(arc_points)], False, secondary, 3)

        # Moving dot on the arc
        rad = np.deg2rad(angle_end)
        dot_x = int(cx + R * np.cos(rad))
        dot_y = int(cy + R * np.sin(rad))
        cv2.circle(frame, (dot_x, dot_y), 6, power, -1)

        # ==== 3) Colourful fingertip links ====
        TIP_IDS = [4, 8, 12, 16, 20]  # thumb/index/middle/ring/pinky
        tip_colors = [
            accent,
            secondary,
            power,
            (0, 255, 0),
            (255, 255, 0),
        ]

        for tid, col in zip(TIP_IDS, tip_colors):
            if tid in pts:
                tx, ty = pts[tid]
                cv2.line(frame, (cx, cy), (tx, ty), col, 2)
                cv2.circle(frame, (tx, ty), 18, col, 2)
                cv2.circle(frame, (tx, ty), 8, col, -1)

        # ==== 4) Extra hologram circles on PINCH ====
        THUMB_TIP = 4
        INDEX_TIP = 8
        if gesture == "PINCH" and THUMB_TIP in pts and INDEX_TIP in pts:
            thumb = np.array(pts[THUMB_TIP], dtype=float)
            index = np.array(pts[INDEX_TIP], dtype=float)
            pinch_center = ((thumb + index) / 2.0).astype(int)
            pcx, pcy = int(pinch_center[0]), int(pinch_center[1])

            # Expanding hologram rings animated over time
            pinch_overlay = frame.copy()
            base_r = 10 + int((np.sin(t * 3) + 1) * 5)  # pulsing
            pinch_radii = [base_r, base_r + 15, base_r + 30]
            for r in pinch_radii:
                cv2.circle(pinch_overlay, (pcx, pcy), r, accent, 2)
            frame[:] = cv2.addWeighted(pinch_overlay, 0.8, frame, 0.2, 0)

            # Little crosshair at pinch
            cv2.line(frame, (pcx - 10, pcy), (pcx + 10, pcy), accent, 2)
            cv2.line(frame, (pcx, pcy - 10), (pcx, pcy + 10), accent, 2)

        # ==== 5) Floating HUD panel with per-gesture theme ====
        text_x = min(cx + 100, w - 220)
        text_y = max(cy - 80, 40)

        panel_w, panel_h = 190, 100
        overlay = frame.copy()
        cv2.rectangle(
            overlay,
            (text_x - 10, text_y - 25),
            (text_x - 10 + panel_w, text_y - 25 + panel_h),
            panel_bg,
            -1,
        )
        frame[:] = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)

        cv2.putText(
            frame,
            f"MODE: {gesture}",
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            accent,
            2,
        )

        # Fake power/scan values – change style by gesture
        t_sin = np.sin(t)
        if gesture == "OPEN":
            power_val = 85 + int(t_sin * 5)
            scan_val = int((t_sin * 0.5 + 0.5) * 100)
        elif gesture == "PINCH":
            power_val = 95  # maxed
            scan_val = 100
        elif gesture == "FIST":
            power_val = 70 + int(abs(t_sin) * 20)
            scan_val = 40 + int((t_sin * 0.5 + 0.5) * 30)
        else:
            power_val = 60
            scan_val = 20

        # POWER bar
        cv2.putText(
            frame,
            f"POWER {power_val:02d}%",
            (text_x, text_y + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            power,
            1,
        )
        cv2.rectangle(
            frame,
            (text_x, text_y + 28),
            (text_x + int(power_val * 1.3), text_y + 40),
            power,
            -1,
        )

        # SCAN bar
        cv2.putText(
            frame,
            f"SCAN  {scan_val:02d}%",
            (text_x, text_y + 58),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            secondary,
            1,
        )
        cv2.rectangle(
            frame,
            (text_x, text_y + 64),
            (text_x + int(scan_val * 1.3), text_y + 76),
            secondary,
            -1,
        )

        # Small label to show theme swap is happening
        cv2.putText(
            frame,
            "GESTURE THEME ACTIVE",
            (text_x, text_y + 94),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            accent,
            1,
        )

    def run(self):
        if not self.cap.isOpened():
            print("Could not open webcam.")
            return

        while True:
            ret, frame = self.cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)  # mirror view

            # Convert to RGB for MediaPipe
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            result = self.hands.process(rgb)
            rgb.flags.writeable = True

            gesture = "NO HAND"
            pts = {}

            if result.multi_hand_landmarks:
                hand_landmarks = result.multi_hand_landmarks[0]
                pts = self._get_landmarks_xy(frame, hand_landmarks)
                gesture = self._classify_gesture(pts)

                # Light skeleton draw (optional)
                self.mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    self.mp_hands.HAND_CONNECTIONS,
                    landmark_drawing_spec=self.mp_drawing.DrawingSpec(
                        color=(0, 255, 0), thickness=1, circle_radius=2
                    ),
                    connection_drawing_spec=self.mp_drawing.DrawingSpec(
                        color=(0, 150, 255), thickness=1, circle_radius=1
                    ),
                )

            # Pick theme for current gesture
            theme = self.themes.get(gesture, self.themes["UNKNOWN"])

            # Draw Iron Man–style HUD with theme + special pinch effects
            self._draw_ironman_hand_hud(frame, pts, gesture, theme)

            cv2.imshow("Iron Man Hand HUD", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC to quit
                break

        self.cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    app = HandARUI()
    app.run()
