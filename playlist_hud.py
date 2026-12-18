"""
Spatial Hologram Spotify HUD for WaveBeats:
- Left Hologram Panel: 2-column grid of playlist cover images (2 side-by-side per row)
  with sub-pixel smooth inertia scrolling.
- Center Frame: Framed hologram camera reticle + Draggable Synced Lyrics HUD.
- Right Hologram Panel: Track list for the selected playlist with smooth pixel scrolling.
- Bottom Now-Playing Bar: Album cover, NOW PLAYING badge, song name, singers/artists,
  animated equalizer, clickable timeline bar, transport controls, and live volume indicator.
"""

from io import BytesIO
import math
import os
import threading
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw
import requests
from dotenv import load_dotenv

from lyrics_hud import DraggableLyricsHUD

try:
    import spotipy
    from spotipy.oauth2 import SpotifyOAuth
except ImportError:
    spotipy = None
    SpotifyOAuth = None

load_dotenv()


class HologramPlaylistHUD:
    """Renders the full-screen spatial hologram Spotify UI around the live webcam feed."""

    def __init__(self) -> None:
        self.playlists: List[Dict] = []
        self.current_playlist_idx: int = 0
        self.playlist_name: str = "CONNECTING..."
        self.tracks: List[Dict[str, str]] = []
        self.status_note: str = ""
        self._loading_tracks: bool = False

        # Live Spotify playback state (polled in background thread so audio & UI stay synced)
        self.is_playing: bool = False
        self.now_title: str = "Not Playing"
        self.now_artist: str = "Select a playlist cover or song to play"
        self.now_album: str = ""
        self.now_uri: Optional[str] = None
        self.now_art_url: Optional[str] = None
        self.progress_ms: int = 0
        self.duration_ms: int = 0
        self.volume_percent: int = 65
        self._last_state_poll: float = 0.0

        # Sub-pixel smooth scroll positions (in pixels!) for Left Grid & Right Track List
        self.pl_scroll_px: float = 0.0
        self.pl_velocity_px: float = 0.0
        self.tr_scroll_px: float = 0.0
        self.tr_velocity_px: float = 0.0

        # Hover & selection tracking
        self.hovered_pl_idx: int = -1
        self.hovered_tr_idx: int = -1
        self.last_select_time: float = 0.0

        # Interactive hitboxes updated each frame
        self._pl_boxes: List[Tuple[int, int, int, int, int]] = []
        self._tr_boxes: List[Tuple[int, int, int, int, int]] = []
        self._btn_boxes: Dict[str, Tuple[int, int, int, int]] = {}
        self._timeline_box: Tuple[int, int, int, int] = (0, 0, 0, 0)
        self._last_frame_size: Tuple[int, int] = (1280, 720)

        # Caches for rounded cover artwork & frosted glass textures
        self._cover_cache: Dict[str, np.ndarray] = {}
        self._glass_cache: Dict[Tuple[int, int], np.ndarray] = {}

        # Floating draggable synced lyrics HUD
        self.lyrics_hud = DraggableLyricsHUD(x=440, y=435, width=400, height=165)

        self._sp = None
        self._lock = threading.Lock()
        self._init_spotify_async()

    @staticmethod
    def _make_rounded_art(bgr_img: np.ndarray, size: int, radius: int = 12) -> np.ndarray:
        """Resize image to square (size x size) with smooth anti-aliased rounded corners."""
        resized = cv2.resize(bgr_img, (size, size), interpolation=cv2.INTER_AREA)
        mask = Image.new("L", (size, size), 0)
        draw = ImageDraw.Draw(mask)
        draw.rounded_rectangle((0, 0, size - 1, size - 1), radius=radius, fill=255)
        alpha = (np.array(mask, dtype=np.float32) / 255.0)[:, :, None]
        bg = np.full_like(resized, (24, 34, 28))
        blended = (resized.astype(np.float32) * alpha + bg.astype(np.float32) * (1.0 - alpha)).astype(
            np.uint8
        )
        return blended

    def _get_cover_tile(self, key: str, url: Optional[str], size: int, seed_idx: int = 0) -> np.ndarray:
        """Return cached rounded thumbnail for a playlist/album URL or generate a sleek gradient tile."""
        cache_key = f"{key}_{size}"
        if cache_key in self._cover_cache:
            return self._cover_cache[cache_key]

        # Generate sleek fallback gradient art immediately while real image downloads
        palettes = [
            ((115, 55, 165), (35, 160, 120)),
            ((165, 95, 45), (45, 55, 145)),
            ((40, 130, 95), (25, 45, 70)),
            ((140, 50, 95), (55, 120, 175)),
            ((55, 90, 155), (30, 175, 130)),
        ]
        c1, c2 = palettes[seed_idx % len(palettes)]
        grad = np.zeros((size, size, 3), dtype=np.uint8)
        for row in range(size):
            t = row / max(1, size - 1)
            grad[row, :] = [
                int(c1[0] * (1 - t) + c2[0] * t),
                int(c1[1] * (1 - t) + c2[1] * t),
                int(c1[2] * (1 - t) + c2[2] * t),
            ]
        # Subtle music wave emblem in placeholder
        mid = size // 2
        cv2.circle(grad, (mid, mid), size // 5, (230, 220, 80), 2, cv2.LINE_AA)
        placeholder = self._make_rounded_art(grad, size, radius=12)
        self._cover_cache[cache_key] = placeholder

        if url:
            def _download():
                try:
                    resp = requests.get(url, timeout=6)
                    if resp.status_code == 200:
                        pil_img = Image.open(BytesIO(resp.content)).convert("RGB")
                        bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
                        rounded = self._make_rounded_art(bgr, size, radius=12)
                        self._cover_cache[cache_key] = rounded
                except Exception:
                    pass

            threading.Thread(target=_download, daemon=True).start()

        return placeholder

    def _load_demo_playlists(self, note: str) -> None:
        demo_lists = [
            {
                "id": "demo_1",
                "name": "Liked Songs",
                "image_url": None,
                "tracks": [
                    {"title": "Resonance", "artist": "HOME", "album": "Odyssey", "duration_ms": 212000, "uri": "", "art_url": None},
                    {"title": "Midnight City", "artist": "M83", "album": "Hurry Up, We're Dreaming", "duration_ms": 243000, "uri": "", "art_url": None},
                    {"title": "Nightcall", "artist": "Kavinsky", "album": "OutRun", "duration_ms": 258000, "uri": "", "art_url": None},
                    {"title": "Tech Noir", "artist": "GUNSHIP", "album": "GUNSHIP", "duration_ms": 297000, "uri": "", "art_url": None},
                    {"title": "Genesis", "artist": "Justice", "album": "Cross", "duration_ms": 229000, "uri": "", "art_url": None},
                    {"title": "Veridis Quo", "artist": "Daft Punk", "album": "Discovery", "duration_ms": 345000, "uri": "", "art_url": None},
                    {"title": "Instant Crush", "artist": "Daft Punk, Julian Casablancas", "album": "RAM", "duration_ms": 337000, "uri": "", "art_url": None},
                    {"title": "Sunset", "artist": "The Midnight", "album": "Endless Summer", "duration_ms": 274000, "uri": "", "art_url": None},
                ],
            },
            {
                "id": "demo_2",
                "name": "Synthwave Drive",
                "image_url": None,
                "tracks": [
                    {"title": "Turbo Killer", "artist": "Carpenter Brut", "album": "Trilogy", "duration_ms": 208000, "uri": "", "art_url": None},
                    {"title": "Running in the Night", "artist": "FM-84, Ollie Wride", "album": "Atlas", "duration_ms": 270000, "uri": "", "art_url": None},
                ],
            },
            {
                "id": "demo_3",
                "name": "Late Night Pop",
                "image_url": None,
                "tracks": [
                    {"title": "Blinding Lights", "artist": "The Weeknd", "album": "After Hours", "duration_ms": 200000, "uri": "", "art_url": None},
                    {"title": "Starboy", "artist": "The Weeknd, Daft Punk", "album": "Starboy", "duration_ms": 230000, "uri": "", "art_url": None},
                ],
            },
            {
                "id": "demo_4",
                "name": "Focus Beats",
                "image_url": None,
                "tracks": [
                    {"title": "Avril 14th", "artist": "Aphex Twin", "album": "Drukqs", "duration_ms": 125000, "uri": "", "art_url": None},
                    {"title": "Kiara", "artist": "Bonobo", "album": "Black Sands", "duration_ms": 230000, "uri": "", "art_url": None},
                ],
            },
        ]
        with self._lock:
            self.playlists = demo_lists
            self.current_playlist_idx = 0
            self.playlist_name = demo_lists[0]["name"].upper()
            self.tracks = demo_lists[0]["tracks"]
            self.now_title = "Nightcall"
            self.now_artist = "Kavinsky"
            self.duration_ms = 258000
            self.progress_ms = 74000
            self.status_note = note
        self.lyrics_hud.sync_track("Nightcall", "Kavinsky", "OutRun", 258000)

    def _init_spotify_async(self) -> None:
        """Authenticate with Spotify, load playlists + cover art, and start live playback sync."""
        def _worker():
            client_id = os.getenv("SPOTIPY_CLIENT_ID", "").strip()
            client_secret = os.getenv("SPOTIPY_CLIENT_SECRET", "").strip()
            redirect_uri = os.getenv("SPOTIPY_REDIRECT_URI", "http://127.0.0.1:8888/callback").strip()

            if not (spotipy and client_id and client_secret):
                self._load_demo_playlists("Demo mode — add SPOTIPY keys in .env")
                return

            try:
                scope = (
                    "user-read-playback-state user-modify-playback-state "
                    "user-read-currently-playing playlist-read-private "
                    "playlist-read-collaborative user-library-read"
                )
                auth = SpotifyOAuth(
                    client_id=client_id,
                    client_secret=client_secret,
                    redirect_uri=redirect_uri,
                    scope=scope,
                    cache_path=".spotipy_cache",
                )
                sp = spotipy.Spotify(auth_manager=auth)
                me = sp.current_user()
                my_id = me.get("id")

                raw_playlists = sp.current_user_playlists(limit=50).get("items", [])
                accessible: List[Dict] = [
                    {"id": "__liked__", "name": "Liked Songs", "image_url": None, "tracks": None}
                ]

                for p in raw_playlists:
                    if not p:
                        continue
                    is_owned = (p.get("owner") or {}).get("id") == my_id
                    is_collab = bool(p.get("collaborative"))
                    if is_owned or is_collab:
                        imgs = p.get("images") or []
                        accessible.append({
                            "id": p["id"],
                            "name": p.get("name") or "Untitled Playlist",
                            "image_url": imgs[0]["url"] if imgs else None,
                            "tracks": None,
                        })

                with self._lock:
                    self._sp = sp
                    self.playlists = accessible
                    self.current_playlist_idx = 0

                self._fetch_playlist_tracks_sync(0)
                with self._lock:
                    empty_first = len(self.tracks) == 0 and len(self.playlists) > 1
                if empty_first:
                    self.select_playlist(1, bypass_cooldown=True)

                # Start background playback state poller (keeps bottom bar & synced lyrics live)
                threading.Thread(target=self._playback_poll_loop, daemon=True).start()

            except Exception as exc:
                print(f"[SPOTIFY ERROR] {exc}")
                with self._lock:
                    self.playlist_name = "SPOTIFY SYNC ERROR"
                    self.status_note = str(exc)[:38]

        threading.Thread(target=_worker, daemon=True).start()

    def _playback_poll_loop(self) -> None:
        """Poll Spotify current_playback every 1.5s to keep audio progress & lyrics synced."""
        while True:
            time.sleep(1.5)
            sp = self._sp
            if not sp:
                continue
            try:
                pb = sp.current_playback()
                if not pb or not pb.get("item"):
                    with self._lock:
                        self.is_playing = False
                    continue

                item = pb["item"]
                album = item.get("album") or {}
                imgs = album.get("images") or []
                artists = ", ".join(a.get("name", "") for a in item.get("artists", []))
                title = item.get("name") or "Unknown Track"
                art_url = imgs[0]["url"] if imgs else None
                dur_ms = int(item.get("duration_ms") or 0)
                prog_ms = int(pb.get("progress_ms") or 0)
                dev = pb.get("device") or {}
                vol = int(dev.get("volume_percent") if dev.get("volume_percent") is not None else self.volume_percent)

                with self._lock:
                    self.is_playing = bool(pb.get("is_playing"))
                    self.now_title = title
                    self.now_artist = artists or "Unknown Artist"
                    self.now_album = album.get("name") or ""
                    self.now_uri = item.get("uri")
                    self.now_art_url = art_url
                    self.duration_ms = dur_ms
                    self.progress_ms = prog_ms
                    self.volume_percent = vol

                self.lyrics_hud.sync_track(title, artists, album.get("name", ""), dur_ms)
            except Exception:
                pass

    def _fetch_playlist_tracks_sync(self, pl_index: int) -> None:
        """Fetch and cache tracks for playlist at pl_index using Spotify's /items endpoint."""
        with self._lock:
            if pl_index < 0 or pl_index >= len(self.playlists):
                return
            pl_entry = self.playlists[pl_index]
            self.playlist_name = pl_entry["name"].upper()
            self.tr_scroll_px = 0.0
            self.tr_velocity_px = 0.0
            self.hovered_tr_idx = -1

            if pl_entry["tracks"] is not None:
                self.tracks = pl_entry["tracks"]
                self.status_note = f"{len(self.tracks)} tracks"
                self._loading_tracks = False
                return

            self._loading_tracks = True
            self.tracks = []
            self.status_note = "Loading tracks..."
            sp = self._sp

        if not sp:
            return

        fetched: List[Dict] = []
        try:
            if pl_entry["id"] == "__liked__":
                saved = sp.current_user_saved_tracks(limit=50).get("items", [])
                for entry in saved:
                    tr = (entry.get("item") or entry.get("track")) if entry else None
                    if tr and tr.get("uri"):
                        alb = tr.get("album") or {}
                        imgs = alb.get("images") or []
                        artists = ", ".join(a["name"] for a in tr.get("artists", []))
                        fetched.append({
                            "title": tr.get("name", "Unknown"),
                            "artist": artists or "Unknown Artist",
                            "album": alb.get("name", ""),
                            "duration_ms": int(tr.get("duration_ms") or 0),
                            "uri": tr["uri"],
                            "art_url": imgs[0]["url"] if imgs else None,
                        })
            else:
                resp = sp._get(f"playlists/{pl_entry['id']}/items", limit=50)
                items = resp.get("items", []) if resp else []
                for entry in items:
                    tr = (entry.get("item") or entry.get("track")) if entry else None
                    if tr and tr.get("uri") and tr.get("type") == "track":
                        alb = tr.get("album") or {}
                        imgs = alb.get("images") or []
                        artists = ", ".join(a["name"] for a in tr.get("artists", []))
                        fetched.append({
                            "title": tr.get("name", "Unknown"),
                            "artist": artists or "Unknown Artist",
                            "album": alb.get("name", ""),
                            "duration_ms": int(tr.get("duration_ms") or 0),
                            "uri": tr["uri"],
                            "art_url": imgs[0]["url"] if imgs else None,
                        })
        except Exception as exc:
            with self._lock:
                self._loading_tracks = False
                self.status_note = f"Err: {str(exc)[:30]}"
            return

        with self._lock:
            pl_entry["tracks"] = fetched
            if not pl_entry.get("image_url") and fetched and fetched[0].get("art_url"):
                pl_entry["image_url"] = fetched[0]["art_url"]
            if self.current_playlist_idx == pl_index:
                self.tracks = fetched
                self.status_note = f"{len(fetched)} tracks"
            self._loading_tracks = False

    def select_playlist(self, pl_index: int, bypass_cooldown: bool = False) -> None:
        now = time.time()
        if not bypass_cooldown and (now - self.last_select_time) < 0.40:
            return
        with self._lock:
            if pl_index < 0 or pl_index >= len(self.playlists):
                return
            self.last_select_time = now
            self.current_playlist_idx = pl_index
        threading.Thread(
            target=self._fetch_playlist_tracks_sync, args=(pl_index,), daemon=True
        ).start()

    def switch_playlist(self, step: int) -> None:
        with self._lock:
            if not self.playlists:
                return
            next_idx = (self.current_playlist_idx + step) % len(self.playlists)
        self.select_playlist(next_idx)

    def apply_scroll_impulse(self, px_velocity: float, side: str = "RIGHT") -> None:
        """Apply smooth sub-pixel momentum to Left (Playlists) or Right (Songs)."""
        if side == "LEFT":
            self.pl_velocity_px = max(-42.0, min(42.0, self.pl_velocity_px + px_velocity))
        else:
            self.tr_velocity_px = max(-42.0, min(42.0, self.tr_velocity_px + px_velocity))

    def play_track_at_index(self, idx: int) -> None:
        """Play selected track immediately on Spotify and sync bottom player + lyrics."""
        now = time.time()
        if (now - self.last_select_time) < 0.65:
            return
        if idx < 0 or idx >= len(self.tracks):
            return

        self.last_select_time = now
        track = self.tracks[idx]
        with self._lock:
            self.now_title = track["title"]
            self.now_artist = track["artist"]
            self.now_album = track.get("album", "")
            self.now_uri = track.get("uri")
            self.now_art_url = track.get("art_url")
            self.duration_ms = int(track.get("duration_ms") or 200000)
            self.progress_ms = 0
            self.is_playing = True

        self.lyrics_hud.sync_track(
            track["title"], track["artist"], track.get("album", ""), self.duration_ms
        )

        if not self._sp or not track.get("uri"):
            return

        def _play_worker(uri: str):
            try:
                devices = self._sp.devices().get("devices", [])
                active_id = next((d["id"] for d in devices if d.get("is_active")), None)
                if not active_id and devices:
                    active_id = devices[0]["id"]
                if not active_id:
                    self.status_note = "Open Spotify app on a device first!"
                    return
                self._sp.start_playback(device_id=active_id, uris=[uri])
            except Exception as exc:
                self.status_note = f"Err: {str(exc)[:28]}"

        threading.Thread(target=_play_worker, args=(track["uri"],), daemon=True).start()

    def seek_percent(self, pct: float) -> None:
        """Seek active Spotify track to percentage (0.0 - 1.0)."""
        pct = max(0.0, min(1.0, pct))
        with self._lock:
            if self.duration_ms <= 0:
                return
            target_ms = int(pct * self.duration_ms)
            self.progress_ms = target_ms

        if not self._sp:
            return

        def _seek_worker(ms: int):
            try:
                self._sp.seek_track(ms)
            except Exception:
                pass

        threading.Thread(target=_seek_worker, args=(target_ms,), daemon=True).start()

    def handle_mouse(self, event: int, x: int, y: int, flags: int, param=None) -> None:
        """Handle mouse dragging on lyrics, clicks on 2-col playlists, songs, and bottom bar."""
        fw, fh = self._last_frame_size
        if self.lyrics_hud.handle_mouse(event, x, y, fw, fh):
            return

        if event == cv2.EVENT_MOUSEMOVE:
            self.hovered_pl_idx = self._hit_test_list(self._pl_boxes, x, y)
            self.hovered_tr_idx = self._hit_test_list(self._tr_boxes, x, y)
        elif event == cv2.EVENT_LBUTTONDOWN:
            # Timeline seek click
            tx1, ty1, tx2, ty2 = self._timeline_box
            if tx1 <= x <= tx2 and (ty1 - 8) <= y <= (ty2 + 8):
                self.seek_percent((x - tx1) / max(1, tx2 - tx1))
                return

            # Bottom transport buttons
            for btn_name, (bx1, by1, bx2, by2) in self._btn_boxes.items():
                if bx1 <= x <= bx2 and by1 <= y <= by2:
                    from actions import perform_action

                    if btn_name == "PREV":
                        perform_action("previous")
                    elif btn_name == "PLAY_PAUSE":
                        perform_action("pause" if self.is_playing else "play")
                        self.is_playing = not self.is_playing
                    elif btn_name == "NEXT":
                        perform_action("next")
                    return

            pl_hit = self._hit_test_list(self._pl_boxes, x, y)
            if pl_hit != -1:
                self.select_playlist(pl_hit)
                return

            tr_hit = self._hit_test_list(self._tr_boxes, x, y)
            if tr_hit != -1:
                self.play_track_at_index(tr_hit)
        elif event == cv2.EVENT_MOUSEWHEEL:
            impulse = -24.0 if flags > 0 else 24.0
            side = "LEFT" if x < (fw // 2) else "RIGHT"
            self.apply_scroll_impulse(impulse, side=side)

    def update_hand_pointer(
        self,
        cursor_px: Optional[Tuple[int, int]],
        is_pinching: bool,
        scroll_px_delta: float = 0.0,
    ) -> None:
        """Update lyrics dragging, smooth pixel scrolling, and pinch selection."""
        fw, fh = self._last_frame_size
        if self.lyrics_hud.update_hand(cursor_px, is_pinching, fw, fh):
            return

        if cursor_px is None:
            self.hovered_pl_idx = -1
            self.hovered_tr_idx = -1
            return

        cx, cy = cursor_px
        side = "LEFT" if cx < (fw // 2) else "RIGHT"
        if scroll_px_delta != 0.0:
            self.apply_scroll_impulse(scroll_px_delta, side=side)

        pl_hit = self._hit_test_list(self._pl_boxes, cx, cy)
        tr_hit = self._hit_test_list(self._tr_boxes, cx, cy)
        self.hovered_pl_idx = pl_hit
        self.hovered_tr_idx = tr_hit

        if is_pinching:
            tx1, ty1, tx2, ty2 = self._timeline_box
            if tx1 <= cx <= tx2 and (ty1 - 10) <= cy <= (ty2 + 10):
                self.seek_percent((cx - tx1) / max(1, tx2 - tx1))
                return
            if pl_hit != -1:
                self.select_playlist(pl_hit)
            elif tr_hit != -1:
                self.play_track_at_index(tr_hit)

    @staticmethod
    def _hit_test_list(boxes: List[Tuple[int, int, int, int, int]], x: int, y: int) -> int:
        for idx, x1, y1, x2, y2 in boxes:
            if x1 <= x <= x2 and y1 <= y <= y2:
                return idx
        return -1

    def _get_cached_glass(self, width: int, height: int) -> np.ndarray:
        key = (width, height)
        if key not in self._glass_cache:
            glass = np.full((height, width, 3), (22, 32, 27), dtype=np.uint8)
            glass[::5, :] = (38, 86, 70)
            self._glass_cache[key] = glass
        return self._glass_cache[key]

    def _blend_roi(self, frame: np.ndarray, x1: int, y1: int, x2: int, y2: int, alpha: float = 0.56) -> None:
        pw, ph = max(1, x2 - x1), max(1, y2 - y1)
        roi = frame[y1:y2, x1:x2]
        glass = self._get_cached_glass(pw, ph)
        cv2.addWeighted(glass, alpha, roi, 1.0 - alpha, 0, dst=roi)

    @staticmethod
    def _fmt_time(ms: int) -> str:
        total_sec = max(0, int(ms // 1000))
        return f"{total_sec // 60}:{total_sec % 60:02d}"

    def draw(self, frame: np.ndarray, cursor_px: Optional[Tuple[int, int]] = None) -> np.ndarray:
        """Render the complete spatial hologram interface onto the webcam frame."""
        h, w, _ = frame.shape
        self._last_frame_size = (w, h)

        # Advance local progress smoothly when playing
        if self.is_playing and self.duration_ms > 0:
            self.progress_ms = min(self.duration_ms, self.progress_ms + 33)

        holo_cyan = (230, 220, 80)
        holo_green = (84, 185, 29)
        dark_bg = (16, 19, 20)

        margin = 16
        top_y = 48
        bottom_bar_h = 74
        bot_y = h - bottom_bar_h - 10

        with self._lock:
            playlists_snap = list(self.playlists)
            tracks_snap = list(self.tracks)
            cur_pl_idx = self.current_playlist_idx
            pl_title = self.playlist_name
            loading = self._loading_tracks
            now_title = self.now_title
            now_artist = self.now_artist
            now_art_url = self.now_art_url
            now_uri = self.now_uri
            is_playing = self.is_playing
            prog_ms = self.progress_ms
            dur_ms = self.duration_ms
            vol_pct = self.volume_percent

        # =========================================================
        # 1. LEFT PANEL: 2-COLUMN PLAYLIST COVER GRID (2 SIDE-BY-SIDE)
        # =========================================================
        lw = 276
        lx1, ly1, lx2, ly2 = margin, top_y, margin + lw, bot_y
        self._blend_roi(frame, lx1, ly1, lx2, ly2)
        cv2.rectangle(frame, (lx1, ly1), (lx2, ly2), holo_cyan, 1)

        cv2.putText(
            frame,
            f"PLAYLISTS ({len(playlists_snap)})",
            (lx1 + 14, ly1 + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            holo_cyan,
            1,
            cv2.LINE_AA,
        )
        cv2.line(frame, (lx1 + 12, ly1 + 36), (lx2 - 12, ly1 + 36), (70, 120, 110), 1)

        grid_top = ly1 + 44
        grid_bot = ly2 - 10
        grid_h = max(80, grid_bot - grid_top)

        cols = 2
        gap = 12
        tile_size = (lw - 24 - gap) // cols  # 2 square covers side-by-side
        cell_h = tile_size + 24

        total_rows = math.ceil(len(playlists_snap) / cols)
        max_pl_scroll = max(0.0, float(total_rows * cell_h - grid_h))
        self.pl_scroll_px = max(0.0, min(max_pl_scroll, self.pl_scroll_px + self.pl_velocity_px))
        self.pl_velocity_px *= 0.85
        if abs(self.pl_velocity_px) < 0.15:
            self.pl_velocity_px = 0.0

        self._pl_boxes = []
        for idx, pl in enumerate(playlists_snap):
            r = idx // cols
            c = idx % cols
            cx1 = lx1 + 12 + c * (tile_size + gap)
            cy1 = int(grid_top + r * cell_h - self.pl_scroll_px)
            cx2 = cx1 + tile_size
            cy2 = cy1 + tile_size

            # Skip cards outside visible viewport
            if cy2 + 20 < grid_top or cy1 > grid_bot:
                continue

            vis_y1 = max(grid_top, cy1)
            vis_y2 = min(grid_bot, cy2)
            if vis_y2 > vis_y1:
                tile_img = self._get_cover_tile(pl["id"], pl.get("image_url"), tile_size, seed_idx=idx)
                src_y1 = vis_y1 - cy1
                src_y2 = src_y1 + (vis_y2 - vis_y1)
                frame[vis_y1:vis_y2, cx1:cx2] = tile_img[src_y1:src_y2, :]

                is_active = idx == cur_pl_idx
                is_hov = idx == self.hovered_pl_idx
                if is_active or is_hov:
                    cv2.rectangle(
                        frame,
                        (cx1 - 2, vis_y1 - 2),
                        (cx2 + 2, vis_y2 + 2),
                        holo_green if is_active else holo_cyan,
                        2,
                    )

            # Playlist title caption below cover
            label_y = cy2 + 14
            if grid_top <= label_y <= grid_bot:
                cv2.putText(
                    frame,
                    pl["name"][:14],
                    (cx1 + 2, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    (145, 255, 175) if idx == cur_pl_idx else (230, 235, 235),
                    1,
                    cv2.LINE_AA,
                )

            self._pl_boxes.append((idx, cx1, max(grid_top, cy1), cx2, min(grid_bot, cy2 + 18)))

        # =========================================================
        # 2. CENTER HOLOGRAM VIEWFINDER + DRAGGABLE SYNCED LYRICS
        # =========================================================
        vx1, vy1, vx2, vy2 = lx2 + 14, top_y, w - 320 - margin - 14, bot_y
        cv2.rectangle(frame, (vx1, vy1), (vx2, vy2), (65, 115, 105), 1)
        b_len = 18
        for (bx, by, dx, dy) in [
            (vx1, vy1, 1, 1),
            (vx2, vy1, -1, 1),
            (vx1, vy2, 1, -1),
            (vx2, vy2, -1, -1),
        ]:
            cv2.line(frame, (bx, by), (bx + dx * b_len, by), holo_cyan, 2)
            cv2.line(frame, (bx, by), (bx, by + dy * b_len), holo_cyan, 2)

        self.lyrics_hud.draw(frame, prog_ms)

        # =========================================================
        # 3. RIGHT PANEL: SMOOTH-SCROLLING TRACK LIST
        # =========================================================
        rw = 320
        rx1, ry1, rx2, ry2 = w - rw - margin, top_y, w - margin, bot_y
        self._blend_roi(frame, rx1, ry1, rx2, ry2)
        cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), holo_cyan, 1)

        cv2.putText(
            frame,
            pl_title[:23],
            (rx1 + 14, ry1 + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.line(frame, (rx1 + 12, ry1 + 36), (rx2 - 12, ry1 + 36), (70, 120, 110), 1)

        list_top = ry1 + 44
        list_bot = ry2 - 10
        list_h = max(80, list_bot - list_top)
        row_h = 46

        max_tr_scroll = max(0.0, float(len(tracks_snap) * row_h - list_h))
        self.tr_scroll_px = max(0.0, min(max_tr_scroll, self.tr_scroll_px + self.tr_velocity_px))
        self.tr_velocity_px *= 0.85
        if abs(self.tr_velocity_px) < 0.15:
            self.tr_velocity_px = 0.0

        self._tr_boxes = []
        if not tracks_snap:
            msg = "Loading songs..." if loading else "No songs in playlist"
            cv2.putText(
                frame,
                msg,
                (rx1 + 16, list_top + 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (190, 220, 210),
                1,
                cv2.LINE_AA,
            )

        for idx, track in enumerate(tracks_snap):
            sy1 = int(list_top + idx * row_h - self.tr_scroll_px)
            sy2 = sy1 + row_h - 5
            if sy2 < list_top or sy1 > list_bot:
                continue

            vis_y1 = max(list_top, sy1)
            vis_y2 = min(list_bot, sy2)
            sx1, sx2 = rx1 + 10, rx2 - 10
            self._tr_boxes.append((idx, sx1, vis_y1, sx2, vis_y2))

            is_active = (now_uri and track.get("uri") == now_uri) or (
                not now_uri and track["title"] == now_title
            )
            is_hov = idx == self.hovered_tr_idx

            if (is_active or is_hov) and (vis_y2 - vis_y1) > 6:
                roi = frame[vis_y1:vis_y2, sx1:sx2]
                tint = np.full(
                    roi.shape, (40, 130, 65) if is_active else (70, 98, 92), dtype=np.uint8
                )
                cv2.addWeighted(tint, 0.48, roi, 0.52, 0, dst=roi)
                cv2.rectangle(
                    frame, (sx1, vis_y1), (sx2, vis_y2), holo_green if is_active else holo_cyan, 1
                )

            if list_top <= sy1 + 18 <= list_bot:
                prefix = f"{idx + 1}  "
                cv2.putText(
                    frame,
                    (prefix + track["title"])[:27],
                    (sx1 + 8, sy1 + 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.46,
                    (145, 255, 175) if is_active else (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
            if list_top <= sy1 + 34 <= list_bot:
                cv2.putText(
                    frame,
                    track["artist"][:31],
                    (sx1 + 26, sy1 + 34),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.37,
                    (180, 215, 205),
                    1,
                    cv2.LINE_AA,
                )

        # =========================================================
        # 4. BOTTOM NOW-PLAYING BAR (ARTWORK, SONG, SINGERS, AUDIO)
        # =========================================================
        by1, by2 = h - bottom_bar_h, h
        cv2.rectangle(frame, (0, by1), (w, by2), dark_bg, -1)
        cv2.line(frame, (0, by1), (w, by1), (55, 105, 95), 1)

        # Album art thumbnail
        art_sz = 52
        ax1, ay1 = 18, by1 + 11
        art_tile = self._get_cover_tile(f"now_{now_title}", now_art_url, art_sz, seed_idx=2)
        frame[ay1 : ay1 + art_sz, ax1 : ax1 + art_sz] = art_tile

        # NOW PLAYING badge + Song Name + Singers
        cv2.putText(
            frame,
            "NOW PLAYING" if is_playing else "PAUSED",
            (ax1 + art_sz + 14, by1 + 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            holo_green if is_playing else holo_cyan,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            now_title[:28],
            (ax1 + art_sz + 14, by1 + 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            now_artist[:34],
            (ax1 + art_sz + 14, by1 + 61),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.41,
            (180, 205, 198),
            1,
            cv2.LINE_AA,
        )

        # Center Transport Buttons + Timeline Progress Bar
        mid_x = w // 2
        btn_y = by1 + 24
        self._btn_boxes = {
            "PREV": (mid_x - 68, btn_y - 14, mid_x - 32, btn_y + 14),
            "PLAY_PAUSE": (mid_x - 18, btn_y - 16, mid_x + 18, btn_y + 16),
            "NEXT": (mid_x + 32, btn_y - 14, mid_x + 68, btn_y + 14),
        }
        cv2.putText(frame, "|<", (mid_x - 58, btn_y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 235, 235), 1, cv2.LINE_AA)
        cv2.circle(frame, (mid_x, btn_y), 16, holo_green, -1)
        pp_icon = "||" if is_playing else ">"
        cv2.putText(frame, pp_icon, (mid_x - 7, btn_y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (12, 20, 16), 2, cv2.LINE_AA)
        cv2.putText(frame, ">|", (mid_x + 40, btn_y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 235, 235), 1, cv2.LINE_AA)

        # Timeline scrubber
        tl_x1, tl_x2 = mid_x - 185, mid_x + 185
        tl_y = by1 + 54
        self._timeline_box = (tl_x1, tl_y - 2, tl_x2, tl_y + 2)
        cv2.putText(frame, self._fmt_time(prog_ms), (tl_x1 - 42, tl_y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 200, 195), 1, cv2.LINE_AA)
        cv2.putText(frame, self._fmt_time(dur_ms), (tl_x2 + 10, tl_y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 200, 195), 1, cv2.LINE_AA)
        cv2.line(frame, (tl_x1, tl_y), (tl_x2, tl_y), (65, 80, 78), 3)
        ratio = (prog_ms / dur_ms) if dur_ms > 0 else 0.0
        fill_x = int(tl_x1 + ratio * (tl_x2 - tl_x1))
        cv2.line(frame, (tl_x1, tl_y), (fill_x, tl_y), holo_green, 3)
        cv2.circle(frame, (fill_x, tl_y), 5, (255, 255, 255), -1)

        # Right side of bottom bar: Live Audio Visualizer Bars + Volume Meter
        eq_x = w - 210
        t_now = time.time()
        for b in range(5):
            bar_h = int(6 + 14 * abs(math.sin(t_now * (5.5 + b * 1.3) + b))) if is_playing else 4
            cv2.rectangle(
                frame,
                (eq_x + b * 7, by1 + 46 - bar_h),
                (eq_x + b * 7 + 4, by1 + 46),
                holo_green if is_playing else (90, 110, 105),
                -1,
            )

        vol_x1, vol_x2 = w - 145, w - 30
        vol_y = by1 + 38
        cv2.putText(frame, f"VOL {vol_pct}%", (vol_x1, vol_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.38, holo_cyan, 1, cv2.LINE_AA)
        cv2.line(frame, (vol_x1, vol_y), (vol_x2, vol_y), (65, 80, 78), 3)
        vol_fill = int(vol_x1 + (vol_pct / 100.0) * (vol_x2 - vol_x1))
        cv2.line(frame, (vol_x1, vol_y), (vol_fill, vol_y), holo_cyan, 3)

        # =========================================================
        # 5. GLOWING FINGERTIP TARGET RETICLE CURSOR
        # =========================================================
        if cursor_px is not None:
            cx, cy = cursor_px
            cv2.circle(frame, (cx, cy), 14, holo_cyan, 1, cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), 4, holo_green, -1, cv2.LINE_AA)
            cv2.line(frame, (cx - 19, cy), (cx - 10, cy), holo_cyan, 1)
            cv2.line(frame, (cx + 10, cy), (cx + 19, cy), holo_cyan, 1)
            cv2.line(frame, (cx, cy - 19), (cx, cy - 10), holo_cyan, 1)
            cv2.line(frame, (cx, cy + 10), (cx, cy + 19), holo_cyan, 1)

        return frame