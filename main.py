"""
Main entrypoint for WaveBeats — Spatial Hologram Gesture-Controlled Spotify Player.
"""

import math
import time
import json
from types import SimpleNamespace

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from gestures import detect_gesture
from actions import perform_action
from utils import ActionCooldown, HandHistory
from playlist_hud import HologramPlaylistHUD

with open("config.json", "r") as f:
    CONFIG = json.load(f)

CAM_INDEX = CONFIG.get("camera_index", 0)
COOLDOWN_MS = CONFIG.get("cooldown_ms", 1500)
HOLD_FRAMES = CONFIG.get("hold_frames", 8)
MAX_HISTORY = CONFIG.get("history_length", 10)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]

WINDOW_NAME = "WaveBeats — Spatial Hologram Media Controller"
cooldown = ActionCooldown(COOLDOWN_MS)
hand_history = HandHistory(MAX_HISTORY)
playlist_hud = HologramPlaylistHUD()

last_candidate = "none"
hold_count = 0
prev_scroll_y = None

cap = cv2.VideoCapture(CAM_INDEX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WINDOW_NAME, 1280, 720)
cv2.setMouseCallback(WINDOW_NAME, playlist_hud.handle_mouse)

base_options = python.BaseOptions(model_asset_path="hand_landmarker.task")
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=CONFIG.get("min_detection_confidence", 0.6),
    min_tracking_confidence=CONFIG.get("min_tracking_confidence", 0.6),
)

with vision.HandLandmarker.create_from_options(options) as landmarker:
    try:
        start_time = time.monotonic()
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to read frame from camera.")
                break

            frame = cv2.flip(frame, 1)
            if frame.shape[1] != 1280 or frame.shape[0] != 720:
                frame = cv2.resize(frame, (1280, 720))

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int((time.monotonic() - start_time) * 1000)

            results = landmarker.detect_for_video(mp_image, timestamp_ms)

            gesture_name = "none"
            cursor_px = None
            hand_tracked = False

            if results.hand_landmarks:
                hand_tracked = True
                raw_landmarks = results.hand_landmarks[0]
                hand_landmarks = SimpleNamespace(landmark=raw_landmarks)

                h, w, _ = frame.shape
                cx = int(hand_landmarks.landmark[9].x * w)
                hand_history.append(cx)

                idx_tip = hand_landmarks.landmark[8]
                mid_tip = hand_landmarks.landmark[12]
                thm_tip = hand_landmarks.landmark[4]
                cursor_px = (int(idx_tip.x * w), int(idx_tip.y * h))

                pinch_dist = math.hypot(idx_tip.x - thm_tip.x, idx_tip.y - thm_tip.y)
                is_pinching = pinch_dist < 0.045

                gesture_name = detect_gesture(hand_landmarks, hand_history, frame.shape, CONFIG)

                # Smooth pixel-level vertical scrolling when holding 2 fingers (index + middle up)
                index_up = idx_tip.y < hand_landmarks.landmark[6].y
                middle_up = mid_tip.y < hand_landmarks.landmark[10].y
                ring_down = hand_landmarks.landmark[16].y > hand_landmarks.landmark[14].y
                pinky_down = hand_landmarks.landmark[20].y > hand_landmarks.landmark[18].y
                two_finger_pose = index_up and middle_up and ring_down and pinky_down

                scroll_px_delta = 0.0
                if two_finger_pose:
                    cur_y = idx_tip.y
                    if prev_scroll_y is not None:
                        dy = cur_y - prev_scroll_y
                        if abs(dy) > 0.0025:
                            scroll_px_delta = dy * 480.0
                    prev_scroll_y = cur_y
                else:
                    prev_scroll_y = None

                allow_holo_click = is_pinching and gesture_name not in ("next", "previous", "quit")
                playlist_hud.update_hand_pointer(
                    cursor_px=cursor_px,
                    is_pinching=allow_holo_click,
                    scroll_px_delta=scroll_px_delta,
                )

                ignored = ("none", "scroll_up", "scroll_down")
                if gesture_name == last_candidate and gesture_name not in ignored:
                    hold_count += 1
                else:
                    last_candidate = gesture_name
                    hold_count = 1 if gesture_name not in ignored else 0

                required_frames = 1 if gesture_name in ("next", "previous") else HOLD_FRAMES

                if gesture_name == "quit" and hold_count >= HOLD_FRAMES:
                    print("Rockstar sign held — quitting")
                    break

                if (
                    gesture_name not in ignored
                    and hold_count >= required_frames
                    and cooldown.is_ready()
                ):
                    if perform_action(gesture_name):
                        cooldown.trigger()
                        hold_count = 0
                        hand_history.clear()

                # Neon cyan skeleton + glowing Spotify green joint nodes
                points = [(int(lm.x * w), int(lm.y * h)) for lm in raw_landmarks]
                for start_idx, end_idx in HAND_CONNECTIONS:
                    cv2.line(frame, points[start_idx], points[end_idx], (230, 220, 80), 2, cv2.LINE_AA)
                for pt in points:
                    cv2.circle(frame, pt, 6, (230, 220, 80), 1, cv2.LINE_AA)
                    cv2.circle(frame, pt, 4, (84, 185, 29), -1, cv2.LINE_AA)
            else:
                hand_history.append(None)
                last_candidate = "none"
                hold_count = 0
                prev_scroll_y = None

            # Render full spatial hologram HUD (2-col playlists, draggable lyrics, songs, bottom bar)
            frame = playlist_hud.draw(frame, cursor_px=cursor_px)

            # Top header bar matching mockup: "Gesture: <name> | Hand Tracked"
            cv2.circle(frame, (24, 24), 9, (84, 185, 29), -1, cv2.LINE_AA)
            cv2.putText(
                frame,
                f"Gesture: {gesture_name}",
                (44, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.68,
                (230, 220, 80),
                2,
                cv2.LINE_AA,
            )
            track_label = "|  Hand Tracked" if hand_tracked else "|  Scanning..."
            cv2.putText(
                frame,
                track_label,
                (260, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.64,
                (84, 185, 29) if hand_tracked else (150, 165, 160),
                1,
                cv2.LINE_AA,
            )

            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord("q"):
                break
            elif key == ord("["):
                playlist_hud.switch_playlist(-1)
            elif key == ord("]"):
                playlist_hud.switch_playlist(1)
            elif key == ord("l"):
                playlist_hud.lyrics_hud.visible = not playlist_hud.lyrics_hud.visible
    finally:
        cap.release()
        cv2.destroyAllWindows()