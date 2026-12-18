"""
Map gestures to system-level media controls using native Windows virtual keys
with keyboard/pyautogui fallbacks.
"""

import ctypes
import logging
import platform

try:
    import keyboard
except Exception:
    keyboard = None

try:
    import pyautogui
except Exception:
    pyautogui = None

logger = logging.getLogger("actions")
logging.basicConfig(level=logging.INFO)

# Windows Virtual-Key codes for hardware media controls
VK_VOLUME_MUTE = 0xAD
VK_VOLUME_DOWN = 0xAE
VK_VOLUME_UP = 0xAF
VK_MEDIA_NEXT_TRACK = 0xB0
VK_MEDIA_PREV_TRACK = 0xB1
VK_MEDIA_PLAY_PAUSE = 0xB3
KEYEVENTF_KEYUP = 0x0002


def _win32_media_key(vk_code: int) -> bool:
    """Send a hardware-level Windows media key event via user32.dll."""
    if platform.system() != "Windows":
        return False
    try:
        ctypes.windll.user32.keybd_event(vk_code, 0, 0, 0)
        ctypes.windll.user32.keybd_event(vk_code, 0, KEYEVENTF_KEYUP, 0)
        return True
    except Exception as e:
        logger.exception("Win32 keybd_event(0x%X) failed: %s", vk_code, e)
        return False


def _send_media(action: str) -> bool:
    """Dispatch media control command to OS."""
    if platform.system() == "Windows":
        vk_map = {
            "play": VK_MEDIA_PLAY_PAUSE,
            "pause": VK_MEDIA_PLAY_PAUSE,
            "next": VK_MEDIA_NEXT_TRACK,
            "previous": VK_MEDIA_PREV_TRACK,
            "volume_up": VK_VOLUME_UP,
            "volume_down": VK_VOLUME_DOWN,
        }
        vk = vk_map.get(action)
        if vk and _win32_media_key(vk):
            return True

    if keyboard:
        try:
            key_map = {
                "play": "play/pause media",
                "pause": "play/pause media",
                "next": "next track",
                "previous": "previous track",
                "volume_up": "volume up",
                "volume_down": "volume down",
            }
            if action in key_map:
                keyboard.send(key_map[action])
                return True
        except Exception as e:
            logger.exception("keyboard media send failed: %s", e)

    if pyautogui:
        try:
            pg_map = {
                "play": "playpause",
                "pause": "playpause",
                "next": "nexttrack",
                "previous": "prevtrack",
                "volume_up": "volumeup",
                "volume_down": "volumedown",
            }
            if action in pg_map:
                pyautogui.press(pg_map[action])
                return True
        except Exception as e:
            logger.exception("pyautogui press failed: %s", e)

    return False


def perform_action(gesture: str) -> bool:
    """Execute the mapped system action for a recognized gesture."""
    g = (gesture or "").lower()
    valid = {"volume_up", "volume_down", "next", "previous", "play", "pause"}
    if g in valid:
        print(f"[TRIGGERED] Executing action: {g}")
        logger.info("Action: %s", g)
        return _send_media(g)

    return False