"""Single-port HTTP + MJPEG + WebSocket + REST HUD server for Marvin Pro.

Endpoints:
  GET  /             -> Minimal English Interactive Web HUD (`static/index.html`)
  GET  /demo         -> 302 redirect to `/`
  GET  /stream       -> Live MJPEG camera stream with SoM overlay
  GET  /frame.jpg    -> Latest single JPEG frame
  GET  /api/status   -> JSON runtime & server status snapshot
  POST /api/command  -> Submit a text manipulation command (`{"text": "..."}`)
  POST /api/stop     -> Immediate cooperative soft-stop
  POST /api/resume   -> Resume from paused/stopped hold
  POST /api/home     -> Return arms safely to home pose
  WS   /ws           -> Real-time status/event/TTS stream + command/audio input

CLI:
  python -m ultra_lavira_marvin.ui.server --shadow --port 8767
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import inspect
import json
import os
import signal
import socket
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Protocol, runtime_checkable
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np
from websockets.frames import Frame, Opcode
from websockets.server import ServerProtocol

from ultra_lavira_marvin.ui.asr_engine import (
    ASRResult,
    LocalASREngine,
    SpeechSegmenter,
    is_stop_command,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
INDEX_HTML_PATH = STATIC_DIR / "index.html"
MAX_HTTP_BODY_BYTES = 65536


# ---------------------------------------------------------------------------
# Pluggable TTS hook interface (default: browser native Web Speech API)
# ---------------------------------------------------------------------------


@dataclass
class TTSAudio:
    """Result returned by a `TTSBackend` implementation."""

    text: str
    backend: str = "browser"
    mime: str = ""
    audio_bytes: bytes = b""


@runtime_checkable
class TTSBackend(Protocol):
    """Pluggable text-to-speech backend protocol."""

    name: str

    async def synthesize(self, text: str) -> Optional[TTSAudio]:
        """Convert reply text into either browser-spoken text or audio bytes."""
        ...

    async def close(self) -> None:
        """Release any resources held by the TTS backend."""
        ...


class BrowserTTSBackend:
    """Default TTS backend that delegates speech synthesis to the browser Web Speech API."""

    name: str = "browser"

    async def synthesize(self, text: str) -> Optional[TTSAudio]:
        clean = str(text or "").strip()
        if not clean:
            return None
        return TTSAudio(text=clean, backend=self.name)

    async def close(self) -> None:
        return None


class NullTTSBackend:
    """No-op TTS backend used when speech output is disabled (`--no-browser-tts`)."""

    name: str = "none"

    async def synthesize(self, text: str) -> Optional[TTSAudio]:
        return None

    async def close(self) -> None:
        return None


# ---------------------------------------------------------------------------
# Fallback placeholder JPEG
# ---------------------------------------------------------------------------


def _make_placeholder_jpeg(
    label: str = "ULTRA-LAVIRA · WAITING FOR CAMERA",
    width: int = 640,
    height: int = 480,
) -> bytes:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:, :] = (18, 13, 9)
    for x in range(0, width, 40):
        cv2.line(img, (x, 0), (x, height), (30, 24, 18), 1)
    for y in range(0, height, 40):
        cv2.line(img, (0, y), (width, y), (30, 24, 18), 1)
    cv2.putText(
        img,
        label,
        (36, height // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (238, 211, 34),
        2,
        cv2.LINE_AA,
    )
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    return bytes(buf) if ok else b""


# ---------------------------------------------------------------------------
# WebSocket Client Wrapper (RFC 6455 via websockets.server.ServerProtocol)
# ---------------------------------------------------------------------------


@dataclass
class _WSClient:
    client_id: int
    writer: asyncio.StreamWriter
    proto: ServerProtocol
    segmenter: SpeechSegmenter
    send_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    closed: bool = False
    last_vad_push_ts: float = 0.0

    async def send_json(self, payload: dict[str, Any]) -> bool:
        if self.closed:
            return False
        raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        try:
            async with self.send_lock:
                if self.closed:
                    return False
                self.proto.send_text(raw)
                out = b"".join(self.proto.data_to_send())
                if out:
                    self.writer.write(out)
                    await self.writer.drain()
            return True
        except Exception:
            self.closed = True
            return False

    async def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            async with self.send_lock:
                self.proto.send_close(1000, "server shutdown")
                out = b"".join(self.proto.data_to_send())
                if out:
                    self.writer.write(out)
                    await self.writer.drain()
        except Exception:
            pass
        try:
            self.writer.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# MarvinHUDServer
# ---------------------------------------------------------------------------


class MarvinHUDServer:
    """Async single-port HTTP + MJPEG + WebSocket + REST server for MarvinRuntime."""

    def __init__(
        self,
        runtime: Any,
        host: str = "0.0.0.0",
        port: int = 8767,
        *,
        asr_engine: Optional[LocalASREngine] = None,
        tts_backend: Optional[TTSBackend] = None,
        browser_tts: bool = True,
        shadow: Optional[bool] = None,
        mjpeg_fps: float = 15.0,
        jpeg_quality: int = 80,
    ) -> None:
        self.runtime = runtime
        self.host = str(host)
        self.port = int(port)
        self.asr = asr_engine
        self.tts_backend: TTSBackend = (
            tts_backend
            if tts_backend is not None
            else (BrowserTTSBackend() if browser_tts else NullTTSBackend())
        )
        self._tts_enabled = bool(browser_tts) and not isinstance(self.tts_backend, NullTTSBackend)
        self.mjpeg_fps = max(2.0, min(30.0, float(mjpeg_fps)))
        self.jpeg_quality = max(35, min(95, int(jpeg_quality)))
        self.shadow = self._infer_shadow_mode(shadow)

        self._server: Optional[asyncio.AbstractServer] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._clients: dict[int, _WSClient] = {}
        self._conn_tasks: set[asyncio.Task[None]] = set()
        self._next_cid = 1
        self._stop_event: Optional[asyncio.Event] = None
        self._sync_task: Optional[asyncio.Task[None]] = None
        self._placeholder_jpeg = _make_placeholder_jpeg()

        self._mode = "vad"
        self._tts_seq = 0
        self._tts_epoch = 0
        self._last_reply = ""
        self._last_transcript = ""
        self._local_events: deque[dict[str, Any]] = deque(maxlen=60)
        self._runtime_sub_cb: Optional[Callable[[dict[str, Any]], None]] = None

        # Optional background thread handle for synchronous callers/tests
        self._bg_thread: Optional[threading.Thread] = None
        self._bg_loop: Optional[asyncio.AbstractEventLoop] = None

    def _infer_shadow_mode(self, explicit: Optional[bool]) -> bool:
        if explicit is not None:
            return bool(explicit)
        attr = getattr(self.runtime, "shadow", None)
        if isinstance(attr, bool):
            return attr
        try:
            st = self.runtime.get_status()
            if isinstance(st, dict) and "mode" in st:
                return str(st["mode"]).lower() != "real"
        except Exception:
            pass
        return True

    @property
    def bound_port(self) -> int:
        if self._server and self._server.sockets:
            return int(self._server.sockets[0].getsockname()[1])
        return self.port

    # ---- Runtime helpers ----

    def _get_runtime_status(self) -> dict[str, Any]:
        try:
            st = self.runtime.get_status()
            if isinstance(st, dict):
                return st
        except Exception as exc:
            return {"state": "ERROR", "message": f"get_status failed: {exc}"}
        return {}

    def _get_frame_jpeg(self) -> bytes:
        for method_name in ("get_frame_jpeg", "get_annotated_jpeg"):
            fn = getattr(self.runtime, method_name, None)
            if not callable(fn):
                continue
            try:
                data = fn()
                if data:
                    return bytes(data)
            except TypeError:
                try:
                    data = fn(quality=self.jpeg_quality)
                    if data:
                        return bytes(data)
                except Exception:
                    pass
            except Exception:
                pass
        return self._placeholder_jpeg

    def _is_runtime_stopped(self) -> bool:
        state = str(self._get_runtime_status().get("state", "")).upper()
        return state in ("STOPPED", "STOPPED_HOLD")

    def _record_local_event(self, etype: str, message: str) -> None:
        self._local_events.append({"type": etype, "ts": time.time(), "message": message})

    def _build_status_payload(
        self,
        msg_type: str = "state",
        extra: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        st = self._get_runtime_status()
        events = list(st.get("events") or st.get("recent_events") or self._local_events)
        hands = st.get("robot_hands") or st.get("hands") or {"left": "empty", "right": "empty"}
        state = str(st.get("state", "IDLE")).upper()

        payload: dict[str, Any] = {
            "type": msg_type,
            "ts": time.time(),
            "ok": state != "ERROR",
            "shadow": self.shadow,
            "mode": "shadow" if self.shadow else "real",
            "state": state,
            "active_goal": st.get("active_goal") or st.get("active_task") or "",
            "active_task": st.get("active_task") or st.get("active_goal") or "",
            "skill": st.get("skill") or "",
            "substatus": st.get("substatus") or st.get("subtask") or st.get("message") or "",
            "last_reply": st.get("last_reply") or self._last_reply,
            "transcript": st.get("transcript") or self._last_transcript,
            "robot_hands": hands,
            "hand_hold": bool(st.get("hand_hold", state == "HAND_HOLD")),
            "stopped": bool(st.get("stopped", state in ("STOPPED", "STOPPED_HOLD"))),
            "events": events[-30:],
            "asr_enabled": self.asr is not None,
            "asr_backend": self.asr.backend if self.asr is not None else "browser",
            "tts_backend": self.tts_backend.name,
            "tts_enabled": self._tts_enabled,
            "clients": len(self._clients),
        }
        if extra:
            payload.update(extra)
        return payload

    async def broadcast(self, payload: dict[str, Any]) -> None:
        if not self._clients:
            return
        dead: list[int] = []
        clients = list(self._clients.values())
        results = await asyncio.gather(
            *(client.send_json(payload) for client in clients),
            return_exceptions=True,
        )
        for client, ok in zip(clients, results):
            if not ok or isinstance(ok, Exception) or client.closed:
                dead.append(client.client_id)
        for cid in dead:
            self._clients.pop(cid, None)

    def _reset_segmenters(self) -> None:
        for client in self._clients.values():
            client.segmenter.reset()

    def _on_runtime_event(self, ev: dict[str, Any]) -> None:
        """Thread-safe event callback registered with `runtime.subscribe()`."""
        loop = self._loop
        if loop is None or loop.is_closed():
            return

        def _schedule() -> None:
            etype = str(ev.get("type", "event")).lower()
            message = str(ev.get("message") or ev.get("msg") or ev.get("reply") or etype)
            self._record_local_event(etype, message)
            reply_text = str(ev.get("reply") or "").strip()
            if reply_text:
                self._last_reply = reply_text
            if etype in ("stop", "stopped", "home", "error"):
                self._tts_epoch += 1
                self._reset_segmenters()
            if reply_text and self._tts_enabled:
                self._tts_seq += 1
                asyncio.create_task(
                    self._dispatch_tts(
                        reply_text,
                        self._tts_seq,
                        self._tts_epoch,
                        interrupt=etype in ("stop", "stopped", "home", "error"),
                    )
                )
            payload = self._build_status_payload(
                msg_type="event",
                extra={"event": {k: v for k, v in ev.items() if k != "status"}},
            )
            asyncio.create_task(self.broadcast(payload))

        try:
            loop.call_soon_threadsafe(_schedule)
        except RuntimeError:
            pass

    async def _dispatch_tts(
        self,
        text: str,
        seq: int,
        epoch: int,
        *,
        interrupt: bool = False,
    ) -> None:
        if not text or not self._tts_enabled or not self._clients:
            return
        try:
            audio = await self.tts_backend.synthesize(text)
        except Exception:
            audio = TTSAudio(text=text, backend="browser")
        if audio is None or epoch != self._tts_epoch or not self._tts_enabled:
            return
        b64 = base64.b64encode(audio.audio_bytes).decode("ascii") if audio.audio_bytes else ""
        await self.broadcast(
            {
                "type": "tts",
                "text": audio.text,
                "backend": audio.backend,
                "mime": audio.mime,
                "b64": b64,
                "seq": seq,
                "interrupt": interrupt,
            }
        )

    async def _periodic_sync_loop(self) -> None:
        assert self._stop_event is not None
        while not self._stop_event.is_set():
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=0.5)
                break
            except asyncio.TimeoutError:
                if self._clients:
                    await self.broadcast(self._build_status_payload("state"))

    # ---- Runtime control wrappers ----

    async def _invoke_submit_utterance(self, text: str) -> dict[str, Any]:
        self._last_transcript = text
        self._tts_epoch += 1
        if is_stop_command(text):
            return await self._invoke_stop(reason=f"utterance:{text}")
        self._record_local_event("command", text)
        res = await asyncio.to_thread(self.runtime.submit_utterance, text)
        reply_text = ""
        if isinstance(res, dict):
            reply_text = str(res.get("reply") or "").strip()
            if reply_text:
                self._last_reply = reply_text
                if self._tts_enabled:
                    self._tts_seq += 1
                    asyncio.create_task(
                        self._dispatch_tts(reply_text, self._tts_seq, self._tts_epoch)
                    )
        status = self._build_status_payload("state")
        await self.broadcast(status)
        return {
            "ok": True,
            "accepted": True,
            "result": res if isinstance(res, dict) else {"value": res},
            "status": status,
        }

    async def _invoke_stop(self, reason: str = "ui_stop") -> dict[str, Any]:
        self._tts_epoch += 1
        self._reset_segmenters()
        self._record_local_event("stop", f"Stop requested ({reason})")
        fn = self.runtime.trigger_stop
        sig = inspect.signature(fn)
        if len(sig.parameters) >= 1:
            res = await asyncio.to_thread(fn, reason)
        else:
            res = await asyncio.to_thread(fn)
        status = self._build_status_payload("state")
        await self.broadcast(status)
        return {
            "ok": True,
            "result": res if isinstance(res, dict) else {},
            "status": status,
        }

    async def _invoke_resume(self) -> dict[str, Any]:
        self._record_local_event("resume", "Resume requested")
        res = await asyncio.to_thread(self.runtime.trigger_resume)
        ok = True
        if isinstance(res, dict) and res.get("ok") is False:
            ok = False
        status = self._build_status_payload("state")
        await self.broadcast(status)
        return {
            "ok": ok,
            "result": res if isinstance(res, dict) else {},
            "status": status,
        }

    async def _invoke_home(self) -> dict[str, Any]:
        self._tts_epoch += 1
        self._record_local_event("home", "Home requested")
        res = await asyncio.to_thread(self.runtime.trigger_home)
        status = self._build_status_payload("state")
        await self.broadcast(status)
        return {
            "ok": True,
            "result": res if isinstance(res, dict) else {},
            "status": status,
        }

    async def _handle_pcm_utterance(self, pcm_bytes: bytes) -> None:
        if self.asr is None or not pcm_bytes or self._is_runtime_stopped():
            return
        res: ASRResult = await asyncio.to_thread(self.asr.transcribe, pcm_bytes, 16000)
        text = res.text.strip()
        if not text:
            return
        await self._invoke_submit_utterance(text)

    # ---- WebSocket message handling ----

    async def _handle_ws_json(self, client: _WSClient, msg: dict[str, Any]) -> None:
        mtype = str(msg.get("type", "")).strip().lower()
        if mtype == "ping":
            await client.send_json({"type": "pong", "ts": time.time()})
            return

        if mtype in ("command", "text"):
            text = str(msg.get("text") or msg.get("command") or "").strip()
            if text:
                asyncio.create_task(self._invoke_submit_utterance(text))
            return

        if mtype == "stop":
            reason = str(msg.get("reason") or "ws_stop")
            asyncio.create_task(self._invoke_stop(reason))
            return

        if mtype == "resume":
            asyncio.create_task(self._invoke_resume())
            return

        if mtype == "home":
            asyncio.create_task(self._invoke_home())
            return

        if mtype in ("tts_toggle", "tts_enabled"):
            self._tts_enabled = bool(msg.get("enabled", True))
            if not self._tts_enabled:
                self._tts_epoch += 1
            await self.broadcast(self._build_status_payload("state"))
            return

        if mtype == "barge_in":
            self._tts_epoch += 1
            return

        if mtype == "mode":
            mode = str(msg.get("mode", "vad")).lower()
            if mode in ("vad", "ptt"):
                self._mode = mode
                client.segmenter.set_mode(mode)
            return

        if mtype == "ptt":
            active = bool(msg.get("active", False))
            if active and client.segmenter.mode != "ptt":
                client.segmenter.set_mode("ptt")
            committed = client.segmenter.set_ptt(active)
            if committed:
                asyncio.create_task(self._handle_pcm_utterance(committed))
            return

    # ---- HTTP / MJPEG / WebSocket transport ----

    async def _send_http(
        self,
        writer: asyncio.StreamWriter,
        status: int,
        reason: str,
        content_type: str,
        body: bytes,
        extra_headers: Optional[dict[str, str]] = None,
    ) -> None:
        hdrs = {
            "Content-Type": content_type,
            "Content-Length": str(len(body)),
            "Cache-Control": "no-store",
            "Connection": "close",
        }
        if extra_headers:
            hdrs.update(extra_headers)
        head = (
            f"HTTP/1.1 {status} {reason}\r\n"
            + "".join(f"{k}: {v}\r\n" for k, v in hdrs.items())
            + "\r\n"
        )
        writer.write(head.encode("latin-1") + body)
        await writer.drain()

    async def _send_json(
        self,
        writer: asyncio.StreamWriter,
        payload: dict[str, Any],
        status: int = 200,
        reason: str = "OK",
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        await self._send_http(writer, status, reason, "application/json; charset=utf-8", body)

    async def _read_json_body(
        self,
        reader: asyncio.StreamReader,
        headers: dict[str, str],
    ) -> tuple[dict[str, Any], Optional[str]]:
        cl_raw = headers.get("content-length", "0").strip()
        try:
            content_length = int(cl_raw)
        except ValueError:
            return {}, "Invalid Content-Length"
        if content_length < 0 or content_length > MAX_HTTP_BODY_BYTES:
            return {}, "Request body too large"
        if content_length == 0:
            return {}, None
        try:
            raw = await asyncio.wait_for(reader.readexactly(content_length), timeout=5.0)
        except Exception:
            return {}, "Failed reading request body"
        if not raw.strip():
            return {}, None
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            return {}, f"Invalid JSON body: {exc}"
        if not isinstance(parsed, dict):
            return {}, "JSON body must be an object"
        return parsed, None

    async def _handle_mjpeg(self, writer: asyncio.StreamWriter) -> None:
        try:
            sock = writer.get_extra_info("socket")
            if sock is not None:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 65536)
        except OSError:
            pass

        head = (
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: multipart/x-mixed-replace; boundary=frame\r\n"
            "Cache-Control: no-cache, no-store, must-revalidate\r\n"
            "Pragma: no-cache\r\n"
            "Connection: close\r\n\r\n"
        ).encode("latin-1")
        writer.write(head)
        await asyncio.wait_for(writer.drain(), timeout=8.0)

        interval = 1.0 / max(1.0, self.mjpeg_fps)
        assert self._stop_event is not None
        try:
            while not self._stop_event.is_set():
                t0 = time.perf_counter()
                jpeg = await asyncio.to_thread(self._get_frame_jpeg)
                part = (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("latin-1")
                    + jpeg
                    + b"\r\n"
                )
                writer.write(part)
                await asyncio.wait_for(writer.drain(), timeout=8.0)
                dt = time.perf_counter() - t0
                await asyncio.sleep(max(0.005, interval - dt))
        except (
            ConnectionResetError,
            BrokenPipeError,
            asyncio.CancelledError,
            asyncio.TimeoutError,
            OSError,
        ):
            pass

    async def _handle_websocket(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        initial_raw: bytes,
    ) -> None:
        proto = ServerProtocol()
        proto.receive_data(initial_raw)
        events = proto.events_received()
        if not events:
            await self._send_http(writer, 400, "Bad Request", "text/plain", b"Invalid WebSocket handshake")
            return
        resp = proto.accept(events[0])
        proto.send_response(resp)
        writer.write(b"".join(proto.data_to_send()))
        await writer.drain()
        if resp.status_code != 101:
            return

        cid = self._next_cid
        self._next_cid += 1
        client = _WSClient(
            client_id=cid,
            writer=writer,
            proto=proto,
            segmenter=SpeechSegmenter(mode=self._mode),
        )
        self._clients[cid] = client
        await client.send_json(self._build_status_payload("state"))

        frag_opcode: Optional[Opcode] = None
        frag_chunks: list[bytes] = []
        assert self._stop_event is not None

        try:
            while not self._stop_event.is_set() and not client.closed:
                data = await reader.read(65536)
                if not data:
                    break
                proto.receive_data(data)
                for ev in proto.events_received():
                    if not isinstance(ev, Frame):
                        continue
                    op = ev.opcode
                    if op == Opcode.PING:
                        async with client.send_lock:
                            proto.send_pong(ev.data)
                            out = b"".join(proto.data_to_send())
                            if out:
                                writer.write(out)
                                await writer.drain()
                        continue
                    if op == Opcode.PONG:
                        continue
                    if op == Opcode.CLOSE:
                        client.closed = True
                        async with client.send_lock:
                            out = b"".join(proto.data_to_send())
                            if out:
                                writer.write(out)
                                await writer.drain()
                        break

                    if op in (Opcode.TEXT, Opcode.BINARY):
                        if ev.fin:
                            msg_op = op
                            payload_bytes = bytes(ev.data)
                        else:
                            frag_opcode = op
                            frag_chunks = [bytes(ev.data)]
                            continue
                    elif op == Opcode.CONT:
                        if frag_opcode is None:
                            continue
                        frag_chunks.append(bytes(ev.data))
                        if not ev.fin:
                            continue
                        msg_op = frag_opcode
                        payload_bytes = b"".join(frag_chunks)
                        frag_opcode = None
                        frag_chunks = []
                    else:
                        continue

                    if msg_op == Opcode.BINARY:
                        if self.asr is None or self._is_runtime_stopped():
                            client.segmenter.reset()
                            continue
                        upd = client.segmenter.feed_pcm(payload_bytes)
                        now = time.monotonic()
                        if now - client.last_vad_push_ts >= 0.08 or upd.committed_pcm is not None:
                            client.last_vad_push_ts = now
                            await client.send_json(
                                {
                                    "type": "vad",
                                    "vad_level": upd.vad_level,
                                    "is_speaking": upd.is_speaking,
                                }
                            )
                        if upd.committed_pcm:
                            asyncio.create_task(self._handle_pcm_utterance(upd.committed_pcm))
                    elif msg_op == Opcode.TEXT:
                        try:
                            parsed = json.loads(payload_bytes.decode("utf-8"))
                            if isinstance(parsed, dict):
                                await self._handle_ws_json(client, parsed)
                        except Exception as exc:
                            await client.send_json({"type": "error", "message": f"Invalid JSON: {exc}"})
        except (ConnectionResetError, BrokenPipeError, asyncio.CancelledError, OSError):
            pass
        finally:
            self._clients.pop(cid, None)
            client.closed = True

    async def _handle_connection(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        task = asyncio.current_task()
        if task is not None:
            self._conn_tasks.add(task)
        try:
            await self._handle_connection_inner(reader, writer)
        finally:
            if task is not None:
                self._conn_tasks.discard(task)

    async def _handle_connection_inner(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        try:
            raw = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=10.0)
        except Exception:
            try:
                writer.close()
            except Exception:
                pass
            return

        try:
            header_text = raw.decode("latin-1")
            lines = header_text.split("\r\n")
            req_line = lines[0].split(" ")
            if len(req_line) < 2:
                await self._send_http(writer, 400, "Bad Request", "text/plain", b"Bad Request")
                return
            method = req_line[0].upper()
            parsed_url = urlsplit(req_line[1])
            path = parsed_url.path
            _ = parse_qs(parsed_url.query)

            headers: dict[str, str] = {}
            for line in lines[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    headers[k.strip().lower()] = v.strip()

            if path == "/ws" and headers.get("upgrade", "").lower() == "websocket":
                await self._handle_websocket(reader, writer, raw)
                return

            # ---- GET endpoints ----
            if method == "GET":
                if path in ("/", "/index.html"):
                    if not INDEX_HTML_PATH.is_file():
                        await self._send_http(
                            writer,
                            500,
                            "Internal Server Error",
                            "text/plain",
                            b"Missing static/index.html",
                        )
                        return
                    html_bytes = INDEX_HTML_PATH.read_bytes()
                    await self._send_http(writer, 200, "OK", "text/html; charset=utf-8", html_bytes)
                    return

                if path == "/demo":
                    await self._send_http(
                        writer,
                        302,
                        "Found",
                        "text/plain",
                        b"Redirecting to /",
                        extra_headers={"Location": "/"},
                    )
                    return

                if path in ("/stream", "/stream/head.mjpg"):
                    await self._handle_mjpeg(writer)
                    return

                if path == "/frame.jpg":
                    jpeg = await asyncio.to_thread(self._get_frame_jpeg)
                    await self._send_http(writer, 200, "OK", "image/jpeg", jpeg)
                    return

                if path in ("/api/status", "/health"):
                    await self._send_json(writer, self._build_status_payload("state"))
                    return

                await self._send_http(writer, 404, "Not Found", "text/plain", b"Not Found")
                return

            # ---- POST REST endpoints ----
            if method == "POST":
                body, err = await self._read_json_body(reader, headers)
                if err is not None:
                    await self._send_json(writer, {"ok": False, "error": err}, status=400, reason="Bad Request")
                    return

                if path == "/api/command":
                    text = str(
                        body.get("text") or body.get("command") or body.get("utterance") or ""
                    ).strip()
                    if not text:
                        await self._send_json(
                            writer,
                            {"ok": False, "error": "Missing non-empty 'text' field"},
                            status=400,
                            reason="Bad Request",
                        )
                        return
                    resp = await self._invoke_submit_utterance(text)
                    await self._send_json(writer, resp)
                    return

                if path == "/api/stop":
                    reason = str(body.get("reason") or "api_stop")
                    resp = await self._invoke_stop(reason)
                    await self._send_json(writer, resp)
                    return

                if path == "/api/resume":
                    resp = await self._invoke_resume()
                    await self._send_json(writer, resp)
                    return

                if path == "/api/home":
                    resp = await self._invoke_home()
                    await self._send_json(writer, resp)
                    return

                await self._send_http(writer, 404, "Not Found", "text/plain", b"Not Found")
                return

            await self._send_http(
                writer,
                405,
                "Method Not Allowed",
                "text/plain",
                b"Method Not Allowed",
                extra_headers={"Allow": "GET, POST"},
            )
        except (ConnectionResetError, BrokenPipeError, asyncio.CancelledError, OSError):
            pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    # ---- Lifecycle ----

    async def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._stop_event = asyncio.Event()

        if hasattr(self.runtime, "subscribe"):
            self._runtime_sub_cb = self._on_runtime_event
            self.runtime.subscribe(self._runtime_sub_cb)

        self._server = await asyncio.start_server(
            self._handle_connection,
            host=self.host,
            port=self.port,
            reuse_address=True,
        )
        self._sync_task = asyncio.create_task(self._periodic_sync_loop())

    async def stop(self) -> None:
        if self._stop_event is not None:
            self._stop_event.set()

        if self._sync_task is not None:
            self._sync_task.cancel()
            try:
                await self._sync_task
            except BaseException:
                pass
            self._sync_task = None

        if self._runtime_sub_cb is not None and hasattr(self.runtime, "unsubscribe"):
            try:
                self.runtime.unsubscribe(self._runtime_sub_cb)
            except Exception:
                pass
            self._runtime_sub_cb = None

        clients = list(self._clients.values())
        self._clients.clear()
        await asyncio.gather(*(client.close() for client in clients), return_exceptions=True)

        conn_tasks = [t for t in self._conn_tasks if not t.done()]
        for task in conn_tasks:
            task.cancel()
        if conn_tasks:
            await asyncio.gather(*conn_tasks, return_exceptions=True)
        self._conn_tasks.clear()

        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

        await self.tts_backend.close()

    async def serve_forever(self) -> None:
        await self.start()
        assert self._stop_event is not None
        try:
            await self._stop_event.wait()
        finally:
            await self.stop()

    def start_background(self, timeout_s: float = 5.0) -> int:
        """Start the server on a background daemon thread and return the bound port."""
        ready = threading.Event()
        err_holder: list[BaseException] = []

        def _thread_main() -> None:
            loop = asyncio.new_event_loop()
            self._bg_loop = loop
            asyncio.set_event_loop(loop)
            try:
                loop.run_until_complete(self.start())
                ready.set()
                assert self._stop_event is not None
                loop.run_until_complete(self._stop_event.wait())
            except BaseException as exc:
                err_holder.append(exc)
                ready.set()
            finally:
                try:
                    loop.run_until_complete(self.stop())
                except Exception:
                    pass
                loop.close()
                self._bg_loop = None

        self._bg_thread = threading.Thread(target=_thread_main, daemon=True, name="marvin-hud-server")
        self._bg_thread.start()
        if not ready.wait(timeout=timeout_s):
            raise TimeoutError("Timed out waiting for MarvinHUDServer to bind")
        if err_holder:
            raise err_holder[0]
        return self.bound_port

    def stop_background(self, timeout_s: float = 5.0) -> None:
        """Stop a server started with `start_background()`."""
        loop = self._bg_loop
        if loop is not None and not loop.is_closed() and self._stop_event is not None:
            loop.call_soon_threadsafe(self._stop_event.set)
        if self._bg_thread is not None:
            self._bg_thread.join(timeout=timeout_s)
            self._bg_thread = None


# ---------------------------------------------------------------------------
# Runtime assembly & CLI entrypoint
# ---------------------------------------------------------------------------


def _resolve_time_scale(args: argparse.Namespace, cell_dict: Optional[dict[str, Any]]) -> float:
    if args.time_scale is not None:
        return float(args.time_scale)
    if isinstance(cell_dict, dict) and cell_dict.get("time_scale") is not None:
        try:
            return float(cell_dict["time_scale"])
        except (TypeError, ValueError):
            pass
    return 2.0


def _build_runtime(args: argparse.Namespace) -> Any:
    """Assemble MarvinRuntime for `--shadow` (offline) or `--real` (hardware) mode."""
    from ultra_lavira_marvin.hw import MARVIN_M6_CCS_40, RealMarvinEnv, from_cell, load_cell
    from ultra_lavira_marvin.perception import SoMTracker, WorkspaceConfig
    from ultra_lavira_marvin.planning import CuRoboMarvinIK
    from ultra_lavira_marvin.runtime import MarvinRuntime, ShadowMarvinEnv, StubVLMPlanner
    from ultra_lavira_marvin.vlm import OpenAIVLMClient, UnifiedVLMPlanner

    shadow = not bool(args.real)
    cell_dict: Optional[dict[str, Any]] = None
    cell_path = args.cell
    if cell_path and os.path.isfile(cell_path):
        cell_dict = load_cell(cell_path)

    spec = from_cell(MARVIN_M6_CCS_40, cell_dict) if cell_dict is not None else MARVIN_M6_CCS_40
    table_z = float(spec.table_z) if hasattr(spec, "table_z") else 0.755
    eff_time_scale = _resolve_time_scale(args, cell_dict)

    if shadow:
        env: Any = ShadowMarvinEnv(spec=spec, table_z=table_z, cell=cell_dict)
    else:
        env = RealMarvinEnv(
            cell_path=cell_path if cell_path and os.path.isfile(cell_path) else None,
            cell=cell_dict,
            fake=False,
            time_scale=eff_time_scale,
        )

    eff_table_z = float(getattr(env, "table_z", table_z))
    if cell_dict is not None and hasattr(WorkspaceConfig, "from_cell"):
        workspace = WorkspaceConfig.from_cell(cell_dict)
    else:
        workspace = WorkspaceConfig(table_z=eff_table_z)
    tracker = SoMTracker(workspace=workspace, table_z=eff_table_z)

    use_live_vlm = (not shadow) or bool(args.vlm) or (
        bool(os.environ.get("LAVIRA_LLM_URL", "").strip()) and not bool(args.stub_vlm)
    )
    if use_live_vlm:
        client = OpenAIVLMClient()
        vlm: Any = UnifiedVLMPlanner(client=client)
    else:
        vlm = StubVLMPlanner()

    ik_solver = None
    if args.ik == "curobo":
        ik_solver = CuRoboMarvinIK(spec, load_meshes=False)

    return MarvinRuntime(
        env=env,
        vlm=vlm,
        tracker=tracker,
        ik_solver=ik_solver,
        workspace=workspace,
        jpeg_quality=int(args.jpeg_quality),
    )


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Ultra-LaViRA · Marvin Pro Interactive Web HUD Server"
    )
    mode_grp = ap.add_mutually_exclusive_group()
    mode_grp.add_argument(
        "--shadow",
        action="store_true",
        help="Run in offline shadow simulation mode (default, safe)",
    )
    mode_grp.add_argument(
        "--real",
        action="store_true",
        help="Connect to real Marvin Pro hardware (requires interactive 'yes' confirmation)",
    )
    ap.add_argument(
        "--cell",
        default="config/marvin_cell.example.json",
        help="Path to Marvin cell calibration JSON (default: config/marvin_cell.example.json)",
    )
    ap.add_argument(
        "--ik",
        default="cpu",
        choices=("cpu", "curobo"),
        help="IK solver backend: cpu (default) or curobo (GPU with CPU fallback)",
    )
    ap.add_argument("--host", default="0.0.0.0", help="HTTP/WS bind host (default: 0.0.0.0)")
    ap.add_argument("--port", type=int, default=8767, help="HTTP/WS bind port (default: 8767)")
    ap.add_argument(
        "--asr",
        action="store_true",
        help="Enable opt-in local Whisper ASR (otherwise browser Web Speech API is used)",
    )
    ap.add_argument("--asr-model", default=None, help="faster-whisper model name when --asr is set")
    ap.add_argument("--asr-device", default=None, help="ASR device: auto | cpu | cuda")
    ap.add_argument("--asr-mock", action="store_true", help="Use zero-dep mock backend for --asr")
    ap.add_argument(
        "--no-browser-tts",
        action="store_true",
        help="Disable browser Web Speech API text-to-speech replies",
    )
    ap.add_argument(
        "--vlm",
        action="store_true",
        help="Use live OpenAI-compatible VLM planner even in --shadow mode",
    )
    ap.add_argument(
        "--stub-vlm",
        action="store_true",
        help="Force offline StubVLMPlanner in --shadow mode even if LAVIRA_LLM_URL is set",
    )
    ap.add_argument(
        "--time-scale",
        type=float,
        default=None,
        help="Motion speed slowdown factor (>= 1.5 required for --real mode; defaults to cell config or 2.0)",
    )
    ap.add_argument("--fps", type=float, default=15.0, help="MJPEG stream FPS (default: 15)")
    ap.add_argument("--jpeg-quality", type=int, default=80, help="JPEG quality 35-95 (default: 80)")
    return ap.parse_args(argv)


def _confirm_real_hardware(args: argparse.Namespace) -> bool:
    """Enforce mandatory safety checks and interactive 'yes' confirmation for --real mode."""
    stop_file = os.environ.get("MARVIN_STOP_FILE", "/tmp/marvin_stop")
    if os.path.exists(stop_file):
        print(
            f"[ABORT] Stop file present ({stop_file}); clear it after verifying workspace safety.",
            file=sys.stderr,
        )
        return False
    cell_dict: Optional[dict[str, Any]] = None
    if args.cell and os.path.isfile(args.cell):
        try:
            cell_dict = json.loads(Path(args.cell).read_text(encoding="utf-8"))
        except Exception:
            cell_dict = None
    eff_time_scale = _resolve_time_scale(args, cell_dict)
    if eff_time_scale < 1.5:
        print(
            f"[ABORT] --real mode requires safe --time-scale >= 1.5 (got {eff_time_scale}).",
            file=sys.stderr,
        )
        return False
    if not sys.stdin.isatty():
        print(
            "[ABORT] --real mode requires an interactive terminal for explicit 'yes' confirmation.",
            file=sys.stderr,
        )
        return False

    print("=" * 68)
    print("REAL MARVIN PRO HARDWARE MODE")
    print(f"  Cell config : {args.cell}")
    print(f"  IK backend  : {args.ik}")
    print(f"  Time scale  : {eff_time_scale} (>= 1.5 safe slowdown)")
    print("  Emergency   : Click STOP / press Esc in HUD, or touch /tmp/marvin_stop")
    print("=" * 68)
    try:
        answer = input("Confirm workspace is clear and type 'yes' to enable real robot motion: ")
    except EOFError:
        return False
    return answer.strip().lower() == "yes"


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(argv)
    shadow = not bool(args.real)

    if not shadow and not _confirm_real_hardware(args):
        print("[ABORT] Real hardware startup declined.", file=sys.stderr)
        return 2

    asr_engine: Optional[LocalASREngine] = None
    if args.asr:
        print("[server] Initializing opt-in LocalASREngine...")
        asr_engine = LocalASREngine(
            model_size=args.asr_model,
            device=args.asr_device,
            mock=True if args.asr_mock else None,
            auto_load=True,
            warmup_on_load=not bool(args.asr_mock),
        )
        print(f"[server] LocalASREngine ready: {asr_engine.backend} ({asr_engine.load_ms:.1f} ms)")

    runtime = _build_runtime(args)
    if hasattr(runtime, "start"):
        runtime.start()

    server = MarvinHUDServer(
        runtime=runtime,
        host=args.host,
        port=args.port,
        asr_engine=asr_engine,
        browser_tts=not bool(args.no_browser_tts),
        shadow=shadow,
        mjpeg_fps=args.fps,
        jpeg_quality=args.jpeg_quality,
    )

    async def _runner() -> None:
        loop = asyncio.get_running_loop()
        await server.start()
        assert server._stop_event is not None
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, server._stop_event.set)
            except NotImplementedError:
                pass
        mode_tag = "SHADOW (offline)" if shadow else "REAL HARDWARE"
        print(
            f"[server] Ultra-LaViRA Marvin HUD [{mode_tag}] listening on "
            f"http://{args.host}:{server.bound_port}"
        )
        try:
            await server._stop_event.wait()
        finally:
            await server.stop()

    try:
        asyncio.run(_runner())
    except KeyboardInterrupt:
        pass
    finally:
        if hasattr(runtime, "close"):
            try:
                runtime.close()
            except Exception:
                pass
        if asr_engine is not None:
            try:
                asr_engine.close()
            except Exception:
                pass
        print("[server] Shutdown complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
