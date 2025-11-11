import time
import base64
import json
import threading
import queue
import asyncio
from typing import Optional, Dict

import cv2
import websockets

GAZE_WS_DEFAULT = "ws://127.0.0.1:8000/ws/gaze"

class GazeClient:
    """Background WebSocket client that streams frames to the gaze endpoint and
    stores the most recent gaze result.

    Parameters
    ----------
    uri : str
        WebSocket URI of the gaze service.
    send_interval_s : float
        Minimum seconds between frame sends (throttle).
    jpeg_quality : int
        JPEG quality (0-100) used when encoding frames.
    double_encode_payload : bool
        If True, double-JSON encodes the payload to accommodate a server that
        incorrectly calls `receive_json()` then `json.loads()` a second time.
    """

    def __init__(
        self,
        uri: str = GAZE_WS_DEFAULT,
        send_interval_s: float = 0.01,
        jpeg_quality: int = 70,
        double_encode_payload: bool = False,
    ) -> None:
        self.uri = uri
        self.send_interval_s = send_interval_s
        self.jpeg_quality = int(max(10, min(100, jpeg_quality)))
        self.double_encode_payload = double_encode_payload

        self._frame_q: "queue.Queue[str]" = queue.Queue(maxsize=1)
        self._latest: Optional[Dict[str, float]] = None
        self._latest_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._thread_entry, daemon=True)
        self._last_sent = 0.0

    # Public API
    def start(self) -> None:
        if not self._thread.is_alive():
            self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)

    def send_frame(self, frame_bgr) -> None:
        """Queue a frame for sending (throttled)."""
        now = time.time()
        if (now - self._last_sent) < self.send_interval_s:
            return
        self._last_sent = now

        ok, buf = cv2.imencode(
            '.jpg', frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]
        )
        if not ok:
            return
        b64 = base64.b64encode(buf.tobytes()).decode('ascii')

        # Keep only the newest frame
        try:
            while True:
                self._frame_q.get_nowait()
        except queue.Empty:
            pass
        try:
            self._frame_q.put_nowait(b64)
        except queue.Full:
            # If the queue is full, drop the frame (prefer newest frame, do not block)
            pass

    def get_latest(self) -> Optional[Dict[str, float]]:
        with self._latest_lock:
            return None if self._latest is None else dict(self._latest)

    # Internal
    def _thread_entry(self) -> None:
        asyncio.run(self._run_loop())

    async def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                async with websockets.connect(self.uri, max_size=8 * 1024 * 1024) as ws:
                    while not self._stop_event.is_set():
                        try:
                            try:
                                b64 = self._frame_q.get_nowait()
                            except queue.Empty:
                                await asyncio.sleep(0.01)
                                continue

                            payload = {"image": b64}
                            text = json.dumps(payload)
                            if self.double_encode_payload:
                                text = json.dumps(text)
                            await ws.send(text)

                            reply = await ws.recv()
                            resp = json.loads(reply)
                            gaze = resp.get("gaze", {})
                            latest = {
                                "x": float(gaze.get("x", 0.5)),
                                "y": float(gaze.get("y", 0.5)),
                                "detected": bool(resp.get("detected", False)),
                                "confidence": float(resp.get("confidence", 0.0)),
                            }
                            # Include landmarks if present
                            if "landmarks" in resp:
                                latest["landmarks"] = resp["landmarks"]
                            with self._latest_lock:
                                self._latest = latest
                        except (asyncio.CancelledError, KeyboardInterrupt):
                            raise
                        except websockets.exceptions.ConnectionClosed as e:
                            print(f"[GazeClient] Connection closed: {e}. Reconnecting...")
                            break  # Exit inner loop to reconnect
                        except Exception as e:  # noqa: BLE001
                            print(f"[GazeClient] Loop error: {e}")
                            await asyncio.sleep(0.1)
            except Exception as e:  # noqa: BLE001
                print(f"[GazeClient] Connection error: {e}. Reconnecting in 1s...")
                await asyncio.sleep(1.0)

__all__ = ["GazeClient", "GAZE_WS_DEFAULT"]
