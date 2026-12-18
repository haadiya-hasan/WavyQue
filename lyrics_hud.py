"""
Draggable, hoverable time-synced lyrics hologram widget for WaveBeats.
Fetches LRC timestamps from LRCLIB (free public API, no key required) and syncs
highlight position directly to Spotify's live playback progress_ms.
"""

import re
import threading
from typing import List, Optional, Tuple

import cv2
import numpy as np
import requests


class DraggableLyricsHUD:
    """Floating translucent lyrics overlay that syncs with Spotify playback and can be dragged."""

    def __init__(self, x: int = 440, y: int = 455, width: int = 400, height: int = 165) -> None:
        self.x = x
        self.y = y
        self.width = width
        self.height = height

        self.visible: bool = True
        self.is_hovered: bool = False
        self.is_dragging: bool = False
        self._drag_offset: Tuple[int, int] = (0, 0)
        self._drag_source: Optional[str] = None  # "MOUSE" or "HAND"

        self._current_track_key: str = ""
        self._lyrics: List[Tuple[int, str]] = []  # [(timestamp_ms, line_text), ...]
        self._status_msg: str = "Play a song to load synced lyrics"
        self._lock = threading.Lock()

    def sync_track(self, title: str, artist: str, album: str = "", duration_ms: int = 0) -> None:
        """Fetch time-synced lyrics in the background whenever the active track changes."""
        key = f"{title}::{artist}".strip()
        if not title or key == self._current_track_key:
            return
        self._current_track_key = key

        with self._lock:
            self._lyrics = []
            self._status_msg = f"Syncing lyrics for {title[:26]}..."

        def _fetch_worker():
            try:
                params = {"track_name": title, "artist_name": artist}
                if album:
                    params["album_name"] = album
                if duration_ms > 0:
                    params["duration"] = int(duration_ms / 1000)

                resp = requests.get("https://lrclib.net/api/get", params=params, timeout=6)
                if resp.status_code != 200:
                    # Fallback search endpoint
                    search_resp = requests.get(
                        "https://lrclib.net/api/search",
                        params={"q": f"{title} {artist}"},
                        timeout=6,
                    )
                    items = search_resp.json() if search_resp.status_code == 200 else []
                    data = items[0] if items else {}
                else:
                    data = resp.json()

                synced_raw = data.get("syncedLyrics") or ""
                plain_raw = data.get("plainLyrics") or ""

                parsed: List[Tuple[int, str]] = []
                if synced_raw:
                    pattern = re.compile(r"\[(\d+):(\d+(?:\.\d+)?)\]\s*(.*)")
                    for line in synced_raw.splitlines():
                        m = pattern.match(line.strip())
                        if m:
                            mins = int(m.group(1))
                            secs = float(m.group(2))
                            txt = m.group(3).strip()
                            if txt:
                                parsed.append((int((mins * 60 + secs) * 1000), txt))
                elif plain_raw:
                    lines = [ln.strip() for ln in plain_raw.splitlines() if ln.strip()]
                    step_ms = max(2500, (duration_ms // max(1, len(lines))) if duration_ms else 3500)
                    parsed = [(i * step_ms, ln) for i, ln in enumerate(lines)]

                with self._lock:
                    self._lyrics = parsed
                    self._status_msg = "" if parsed else "No synced lyrics found for this track"
            except Exception:
                with self._lock:
                    self._lyrics = []
                    self._status_msg = "Lyrics unavailable offline"

        threading.Thread(target=_fetch_worker, daemon=True).start()

    def _hit_test(self, px: int, py: int) -> bool:
        return self.x <= px <= (self.x + self.width) and self.y <= py <= (self.y + self.height)

    def _clamp_position(self, frame_w: int, frame_h: int) -> None:
        self.x = max(12, min(frame_w - self.width - 12, self.x))
        self.y = max(48, min(frame_h - self.height - 86, self.y))

    def handle_mouse(self, event: int, x: int, y: int, frame_w: int, frame_h: int) -> bool:
        """Handle mouse hover and click-dragging. Returns True if event was consumed."""
        if not self.visible:
            return False

        if event == cv2.EVENT_MOUSEMOVE:
            self.is_hovered = self._hit_test(x, y)
            if self.is_dragging and self._drag_source == "MOUSE":
                self.x = x - self._drag_offset[0]
                self.y = y - self._drag_offset[1]
                self._clamp_position(frame_w, frame_h)
                return True
        elif event == cv2.EVENT_LBUTTONDOWN:
            if self._hit_test(x, y):
                self.is_dragging = True
                self._drag_source = "MOUSE"
                self._drag_offset = (x - self.x, y - self.y)
                return True
        elif event == cv2.EVENT_LBUTTONUP:
            if self.is_dragging and self._drag_source == "MOUSE":
                self.is_dragging = False
                self._drag_source = None
                return True
        return False

    def update_hand(
        self, cursor_px: Optional[Tuple[int, int]], is_pinching: bool, frame_w: int, frame_h: int
    ) -> bool:
        """Allow pinching inside the lyrics box to grab and drag it in mid-air."""
        if not self.visible or cursor_px is None:
            if self._drag_source == "HAND":
                self.is_dragging = False
                self._drag_source = None
            self.is_hovered = False
            return False

        cx, cy = cursor_px
        inside = self._hit_test(cx, cy)
        self.is_hovered = inside or (self.is_dragging and self._drag_source == "HAND")

        if is_pinching:
            if not self.is_dragging and inside:
                self.is_dragging = True
                self._drag_source = "HAND"
                self._drag_offset = (cx - self.x, cy - self.y)
                return True
            if self.is_dragging and self._drag_source == "HAND":
                self.x = cx - self._drag_offset[0]
                self.y = cy - self._drag_offset[1]
                self._clamp_position(frame_w, frame_h)
                return True
        else:
            if self.is_dragging and self._drag_source == "HAND":
                self.is_dragging = False
                self._drag_source = None

        return self.is_dragging

    def draw(self, frame: np.ndarray, progress_ms: int) -> None:
        """Render the floating synced lyrics box onto the center webcam canvas."""
        if not self.visible:
            return

        h, w, _ = frame.shape
        self._clamp_position(w, h)
        x1, y1, x2, y2 = self.x, self.y, self.x + self.width, self.y + self.height

        # Fast ROI translucent backdrop
        roi = frame[y1:y2, x1:x2]
        bg_color = (34, 48, 40) if (self.is_hovered or self.is_dragging) else (20, 26, 24)
        tint = np.full(roi.shape, bg_color, dtype=np.uint8)
        cv2.addWeighted(tint, 0.62, roi, 0.38, 0, dst=roi)

        holo_cyan = (230, 220, 80)
        holo_green = (84, 185, 29)
        border_col = holo_green if self.is_dragging else (holo_cyan if self.is_hovered else (95, 130, 120))
        cv2.rectangle(frame, (x1, y1), (x2, y2), border_col, 2 if self.is_hovered else 1)

        # Drag handle bar
        header_txt = "SYNCED LYRICS  [DRAG TO MOVE]" if self.is_hovered else "SYNCED LYRICS"
        cv2.putText(
            frame,
            header_txt,
            (x1 + 12, y1 + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            holo_green if self.is_hovered else holo_cyan,
            1,
            cv2.LINE_AA,
        )
        cv2.line(frame, (x1 + 10, y1 + 28), (x2 - 10, y1 + 28), (70, 110, 100), 1)

        with self._lock:
            lyrics_snap = list(self._lyrics)
            status_msg = self._status_msg

        if not lyrics_snap:
            cv2.putText(
                frame,
                status_msg[:44],
                (x1 + 14, y1 + 78),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (195, 215, 205),
                1,
                cv2.LINE_AA,
            )
            return

        # Find current lyric line index matching progress_ms
        active_idx = 0
        for i, (ts, _) in enumerate(lyrics_snap):
            if progress_ms >= ts:
                active_idx = i
            else:
                break

        # Display 3 lines: previous (dim), current (bright emerald), next (soft white)
        offsets = [(-1, 56, 0.45, (140, 160, 155), 1), (0, 92, 0.56, (125, 255, 165), 2), (1, 128, 0.46, (215, 225, 220), 1)]
        for rel, y_off, scale, color, thick in offsets:
            idx = active_idx + rel
            if 0 <= idx < len(lyrics_snap):
                line_text = lyrics_snap[idx][1][:42]
                if rel == 0:
                    # Subtle glow pill behind active lyric
                    pill_y1, pill_y2 = y1 + y_off - 20, y1 + y_off + 9
                    p_roi = frame[pill_y1:pill_y2, x1 + 8 : x2 - 8]
                    p_tint = np.full(p_roi.shape, (40, 115, 60), dtype=np.uint8)
                    cv2.addWeighted(p_tint, 0.40, p_roi, 0.60, 0, dst=p_roi)
                cv2.putText(
                    frame,
                    line_text,
                    (x1 + 14, y1 + y_off),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    scale,
                    color,
                    thick,
                    cv2.LINE_AA,
                )