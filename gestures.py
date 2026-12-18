"""
Gesture detection logic based on MediaPipe hand landmarks.

Gesture mapping:
  - Rockstar sign (index + pinky up, middle + ring down) -> "quit"
  - Two-finger sign (index + middle up) moved up/down    -> "scroll_up" / "scroll_down"
  - Finger gun pointed up + swipe right                  -> "next"
  - Finger gun pointed up + swipe left                   -> "previous"
  - Complete closed fist (all 4 fingers & thumb tucked)  -> "pause"
  - Open palm (all 5 fingers extended)                   -> "play"
  - Thumbs up / thumbs down (4 fingers curled)           -> "volume_up" / "volume_down"
"""

import math
from collections import deque

# MediaPipe landmark indices
# Thumb: 1(CMC), 2(MCP), 3(IP), 4(TIP)
# Index(8), Middle(12), Ring(16), Pinky(20): MCP -> PIP -> DIP -> TIP
TIPS = [4, 8, 12, 16, 20]
PIPS = [3, 6, 10, 14, 18]

MARGIN_Y = 0.02


def _finger_is_up(landmarks, tip_idx: int, pip_idx: int) -> bool:
    """Return True if a non-thumb finger tip is above its PIP joint."""
    tip = landmarks.landmark[tip_idx]
    pip = landmarks.landmark[pip_idx]
    return (tip.y + MARGIN_Y) < pip.y


def _thumb_is_extended(landmarks) -> bool:
    """Return True if thumb tip is extended away from the index MCP / palm."""
    thumb_tip = landmarks.landmark[4]
    thumb_ip = landmarks.landmark[3]
    index_mcp = landmarks.landmark[5]

    tip_to_ip = math.hypot(thumb_tip.x - thumb_ip.x, thumb_tip.y - thumb_ip.y)
    tip_to_index_mcp = math.hypot(thumb_tip.x - index_mcp.x, thumb_tip.y - index_mcp.y)
    return tip_to_ip > 0.04 and tip_to_index_mcp > 0.075


def _thumb_extended_up(landmarks) -> bool:
    """Thumb extended and pointing upward."""
    tip = landmarks.landmark[4]
    ip = landmarks.landmark[3]
    return _thumb_is_extended(landmarks) and ((tip.y + MARGIN_Y) < ip.y)


def _thumb_extended_down(landmarks) -> bool:
    """Thumb extended and pointing downward."""
    tip = landmarks.landmark[4]
    ip = landmarks.landmark[3]
    return _thumb_is_extended(landmarks) and ((tip.y - MARGIN_Y) > ip.y)


def _is_complete_closed_fist(
    landmarks, index_up: bool, middle_up: bool, ring_up: bool, pinky_up: bool
) -> bool:
    """
    Complete closed fist: all 4 main fingers curled down AND thumb tucked tightly
    into the curled fingers/palm (not sticking out).
    """
    if index_up or middle_up or ring_up or pinky_up:
        return False

    thumb_tip = landmarks.landmark[4]
    index_pip = landmarks.landmark[6]
    middle_pip = landmarks.landmark[10]
    index_mcp = landmarks.landmark[5]

    dist_to_index_pip = math.hypot(thumb_tip.x - index_pip.x, thumb_tip.y - index_pip.y)
    dist_to_middle_pip = math.hypot(thumb_tip.x - middle_pip.x, thumb_tip.y - middle_pip.y)
    dist_to_index_mcp = math.hypot(thumb_tip.x - index_mcp.x, thumb_tip.y - index_mcp.y)

    return min(dist_to_index_pip, dist_to_middle_pip, dist_to_index_mcp) < 0.08


def _is_rockstar_sign(index_up: bool, middle_up: bool, ring_up: bool, pinky_up: bool) -> bool:
    """Rockstar / horns sign: Index and Pinky extended up; Middle and Ring curled down."""
    return index_up and pinky_up and (not middle_up) and (not ring_up)


def _is_two_finger_scroll(index_up: bool, middle_up: bool, ring_up: bool, pinky_up: bool) -> bool:
    """Peace / two-finger sign (index + middle up, ring + pinky down) for scrolling the playlist."""
    return index_up and middle_up and (not ring_up) and (not pinky_up)


def _is_finger_gun_up(
    landmarks, index_up: bool, middle_up: bool, ring_up: bool, pinky_up: bool
) -> bool:
    """
    Finger gun pointed up in the air:
      - Index finger pointing straight up (tip clearly above PIP and MCP)
      - Thumb extended outward/upward
      - Middle, ring, and pinky fingers curled down
    """
    if not index_up or middle_up or ring_up or pinky_up:
        return False

    index_tip = landmarks.landmark[8]
    index_mcp = landmarks.landmark[5]
    pointing_up = (index_tip.y + 0.05) < index_mcp.y

    return pointing_up and _thumb_is_extended(landmarks)


def detect_gesture(hand_landmarks, hand_history, frame_shape, config) -> str:
    """Classify landmarks and motion history into a media or playlist control command."""
    index_up = _finger_is_up(hand_landmarks, TIPS[1], PIPS[1])
    middle_up = _finger_is_up(hand_landmarks, TIPS[2], PIPS[2])
    ring_up = _finger_is_up(hand_landmarks, TIPS[3], PIPS[3])
    pinky_up = _finger_is_up(hand_landmarks, TIPS[4], PIPS[4])

    all_four_up = index_up and middle_up and ring_up and pinky_up
    all_four_down = (not index_up) and (not middle_up) and (not ring_up) and (not pinky_up)

    # 1. Rockstar sign (Index + Pinky up, Middle + Ring down) -> quit
    if _is_rockstar_sign(index_up, middle_up, ring_up, pinky_up):
        return "quit"

    # Track vertical palm Y history for two-finger hologram playlist scrolling
    palm_y = hand_landmarks.landmark[9].y
    maxlen = getattr(hand_history.history, "maxlen", 10)
    if not hasattr(hand_history, "y_history"):
        hand_history.y_history = deque(maxlen=maxlen)
    hand_history.y_history.append(palm_y)

    # 2. Two-finger sign moved vertically -> scroll hologram playlist
    if _is_two_finger_scroll(index_up, middle_up, ring_up, pinky_up):
        ys = list(hand_history.y_history)
        if len(ys) >= 3:
            dy = ys[-1] - ys[0]
            scroll_thresh = float(config.get("scroll_norm_threshold", 0.045))
            if dy < -scroll_thresh:
                return "scroll_up"
            elif dy > scroll_thresh:
                return "scroll_down"
        return "none"

    # 3. Finger gun pointed up + horizontal shift -> next / previous
    if _is_finger_gun_up(hand_landmarks, index_up, middle_up, ring_up, pinky_up):
        xs = [x for x in hand_history.history if x is not None]
        if len(xs) >= 3:
            dx = xs[-1] - xs[0]
            frame_w = frame_shape[1]
            norm_dx = dx / max(1, frame_w)
            swipe_threshold = float(config.get("swipe_norm_threshold", 0.11))
            if norm_dx > swipe_threshold:
                return "next"
            elif norm_dx < -swipe_threshold:
                return "previous"
        return "none"

    # 4. Complete closed fist (all 4 fingers down + thumb tucked in) -> pause
    if _is_complete_closed_fist(hand_landmarks, index_up, middle_up, ring_up, pinky_up):
        return "pause"

    # 5. Open palm (all 5 fingers extended) -> play
    if all_four_up and _thumb_extended_up(hand_landmarks):
        return "play"

    # 6. Thumbs up / thumbs down (with all 4 other fingers curled) -> volume control
    if all_four_down and _thumb_extended_up(hand_landmarks):
        return "volume_up"
    if all_four_down and _thumb_extended_down(hand_landmarks):
        return "volume_down"

    # 7. Optional anti-clockwise wrist rotation fallback -> volume_down
    def get_hand_angle(landmarks):
        wrist = landmarks.landmark[0]
        palm = landmarks.landmark[9]
        return math.degrees(math.atan2(palm.y - wrist.y, palm.x - wrist.x))

    if not hasattr(hand_history, "angle_history"):
        hand_history.angle_history = deque(maxlen=maxlen)
    hand_history.angle_history.append(get_hand_angle(hand_landmarks))

    angles = list(hand_history.angle_history)
    if len(angles) >= 3:
        d_angle = angles[-1] - angles[0]
        rot_thresh = float(config.get("rotation_angle_threshold", -25))
        if d_angle < rot_thresh:
            return "volume_down"

    return "none"