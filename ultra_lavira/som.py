"""Language Action (LA) Set-of-Mark (SoM) overlay renderer and lightweight stdlib selection server."""
from __future__ import annotations

import html
import http.server
import json
import queue
import socketserver
import threading
import time
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
from scipy import ndimage

# RGB colour palette by grasp state
COL_BODY = (46, 204, 113)      # green: standard body grasp
COL_LOCAL = (0, 210, 211)      # cyan: local handle/waist refined grasp
COL_RIM = (255, 179, 43)       # amber: hollow rim grasp
COL_SKIP = (145, 152, 165)     # grey: ungraspable / skipped / in drop zone
COL_SELECTED = (255, 45, 170)  # magenta: currently selected target


def _obj_color(o: dict, selected_mark: int | None) -> tuple[int, int, int]:
    if selected_mark is not None and o.get("mark") == selected_mark:
        return COL_SELECTED
    if not o.get("graspable", True):
        return COL_SKIP
    mode = o.get("grasp_mode") or o.get("grasp_hint")
    if mode == "local":
        return COL_LOCAL
    if mode == "rim":
        return COL_RIM
    return COL_BODY


def _mask_anchor_uv(mask: np.ndarray | None, box: list[float], H: int, W: int) -> tuple[int, int]:
    if mask is not None and np.any(mask):
        ys, xs = np.nonzero(mask)
        y1, y2 = max(0, int(ys.min()) - 1), min(H, int(ys.max()) + 2)
        x1, x2 = max(0, int(xs.min()) - 1), min(W, int(xs.max()) + 2)
        sub = np.pad(mask[y1:y2, x1:x2], 1, mode="constant", constant_values=False)
        edt = ndimage.distance_transform_edt(sub)
        cy, cx = np.unravel_index(int(np.argmax(edt)), edt.shape)
        return int(np.clip(x1 + cx - 1, 10, W - 10)), int(np.clip(y1 + cy - 1, 14, H - 10))
    cx = int(0.5 * (box[0] + box[2]) / 1000.0 * W)
    cy = int(0.5 * (box[1] + box[3]) / 1000.0 * H)
    return int(np.clip(cx, 10, W - 10)), int(np.clip(cy, 14, H - 10))


def _project_world_uv(p_world: list[float], cam: dict | None, H: int, W: int, allow_outside: bool = False) -> tuple[int, int] | None:
    if not cam or "intrinsic_matrix" not in cam or "extrinsic_matrix" not in cam:
        return None
    T_w_usd = np.asarray(cam["extrinsic_matrix"], float)
    K = np.asarray(cam["intrinsic_matrix"], float)
    p_usd = np.linalg.inv(T_w_usd)[:3, :] @ np.r_[np.asarray(p_world, float)[:3], 1.0]
    depth = -float(p_usd[2])   # USD frame: -z forward, +y up
    if depth <= 0.05:
        return None
    u = float(p_usd[0] / depth * K[0, 0] + K[0, 2])
    v = float((-p_usd[1]) / depth * K[1, 1] + K[1, 2])
    if allow_outside or (0 <= u < W and 0 <= v < H):
        return int(round(u)), int(round(v))
    return None


def render_som(
    rgb: np.ndarray,
    objs: list[dict],
    *,
    selected_mark: int | None = None,
    status_text: str = "",
    place_uv: tuple[int, int] | None = None,
    place_world: list[float] | None = None,
    cam: dict | None = None,
) -> np.ndarray:
    """Render SAM masks, contours, deepest-interior `#N` badges, and status HUD (returns RGB uint8)."""
    base = np.ascontiguousarray(np.asarray(rgb, np.uint8)[..., :3])
    H, W = base.shape[:2]
    vis = base.astype(np.float32)

    for o in objs:
        col = np.array(_obj_color(o, selected_mark), np.float32)
        m = o.get("mask")
        is_sel = selected_mark is not None and o.get("mark") == selected_mark
        alpha = 0.45 if is_sel else (0.34 if o.get("graspable", True) else 0.18)
        if m is not None and m.shape == (H, W) and np.any(m):
            vis[m] = vis[m] * (1.0 - alpha) + col * alpha
            edge = m & (~ndimage.binary_erosion(m, iterations=2 if is_sel else 1))
            vis[edge] = col

    out = np.clip(vis, 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)

    sc = max(1.0, float(W) / 640.0)
    hud_h = int(round(26 * sc))

    if place_uv is None and place_world is not None and cam is not None:
        place_uv = _project_world_uv(place_world, cam, H, W, allow_outside=True)
    if place_uv is not None:
        pu, pv = int(place_uv[0]), int(place_uv[1])
        if 0 <= pu < W and 0 <= pv < H:
            rad = int(round(11 * sc))
            thk = max(2, int(round(2 * sc)))
            cv2.circle(bgr, (pu, pv), rad, (255, 220, 40), thk, cv2.LINE_AA)
            cv2.drawMarker(bgr, (pu, pv), (255, 220, 40), cv2.MARKER_CROSS, int(round(13 * sc)), thk)
            cv2.putText(
                bgr, "DROP", (max(6, pu - int(22 * sc)), max(hud_h + 14, pv - int(15 * sc))),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48 * sc, (255, 220, 40), max(1, int(round(1.5 * sc))), cv2.LINE_AA,
            )
        else:
            arrow = "<- DROP (basket)" if pu < 0 else ("DROP ->" if pu >= W else "DROP")
            (aw, ah), _ = cv2.getTextSize(arrow, cv2.FONT_HERSHEY_SIMPLEX, 0.45 * sc, max(1, int(round(sc))))
            cu = int(np.clip(pu, 8, W - aw - 16))
            cv = int(np.clip(pv, hud_h + ah + 10, H - 18))
            cv2.rectangle(bgr, (cu, cv - ah - 6), (min(W - 4, cu + aw + 10), cv + 6), (20, 28, 38), -1)
            cv2.rectangle(bgr, (cu, cv - ah - 6), (min(W - 4, cu + aw + 10), cv + 6), (255, 220, 40), max(1, int(round(sc))))
            cv2.putText(bgr, arrow, (cu + 5, cv), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * sc, (255, 220, 40), max(1, int(round(sc))), cv2.LINE_AA)

    for o in objs:
        col_rgb = _obj_color(o, selected_mark)
        col_bgr = (int(col_rgb[2]), int(col_rgb[1]), int(col_rgb[0]))
        m = o.get("mask")
        b = o.get("box", [0, 0, 0, 0])
        is_sel = selected_mark is not None and o.get("mark") == selected_mark

        if is_sel or m is None or not np.any(m):
            x1, y1 = int(b[0] / 1000.0 * W), int(b[1] / 1000.0 * H)
            x2, y2 = int(b[2] / 1000.0 * W), int(b[3] / 1000.0 * H)
            cv2.rectangle(bgr, (x1, y1), (x2, y2), col_bgr, max(2, int(round(2 * sc))) if is_sel else 1, cv2.LINE_AA)

        gp = o.get("grasp_plan")
        if cam is not None and gp is not None and (is_sel or o.get("grasp_mode") == "local"):
            guv = _project_world_uv(gp["tcp"], cam, H, W)
            if guv is not None:
                cv2.drawMarker(
                    bgr, guv, (255, 255, 255), cv2.MARKER_TILTED_CROSS,
                    int(round(12 * sc)), max(2, int(round(2 * sc))),
                )

        au, av = _mask_anchor_uv(m if (m is not None and m.shape == (H, W)) else None, b, H, W)
        mark = int(o.get("mark", 0))
        short_name = str(o.get("name", "obj"))[:18]
        tag = f"#{mark}"
        label = f"#{mark} {short_name}"
        font = cv2.FONT_HERSHEY_SIMPLEX

        f_tag = 0.56 * sc
        t_tag = max(2, int(round(2 * sc)))
        (tw, th), _ = cv2.getTextSize(tag, font, f_tag, t_tag)
        pad_x, pad_y = int(round(5 * sc)), int(round(4 * sc))
        px1 = max(2, min(W - tw - 2 * pad_x - 2, au - tw // 2 - pad_x))
        py1 = max(hud_h + 4, min(H - th - 2 * pad_y - 2, av - th // 2 - pad_y))
        px2, py2 = px1 + tw + 2 * pad_x, py1 + th + 2 * pad_y
        cv2.rectangle(bgr, (px1, py1), (px2, py2), (18, 22, 28), -1)
        cv2.rectangle(bgr, (px1, py1), (px2, py2), col_bgr, t_tag, cv2.LINE_AA)
        cv2.putText(bgr, tag, (px1 + pad_x, py2 - pad_y), font, f_tag, (255, 255, 255), t_tag, cv2.LINE_AA)

        f_lbl = 0.42 * sc
        t_lbl = max(1, int(round(1.2 * sc)))
        (lw, lh), _ = cv2.getTextSize(label, font, f_lbl, t_lbl)
        lx1 = max(2, min(W - lw - 8, px1))
        ly2 = max(hud_h + lh + 6, py1 - 3)
        ly1 = ly2 - lh - 6
        if ly1 < hud_h + 2:
            ly1 = min(H - lh - 6, py2 + 3)
            ly2 = ly1 + lh + 6
        cv2.rectangle(bgr, (lx1, ly1), (lx1 + lw + 8, ly2), (15, 18, 24), -1)
        cv2.putText(bgr, label, (lx1 + 4, ly2 - 3), font, f_lbl, col_bgr, t_lbl, cv2.LINE_AA)

    n_grasp = sum(1 for o in objs if o.get("graspable", True))
    hud = f"Ultra-LaViRA SoM ({W}x{H}) | {n_grasp}/{len(objs)} graspable"
    if status_text:
        hud += f" | {status_text}"
    overlay = bgr.copy()
    cv2.rectangle(overlay, (0, 0), (W, hud_h), (16, 20, 26), -1)
    bgr = cv2.addWeighted(overlay, 0.78, bgr, 0.22, 0.0)
    cv2.putText(
        bgr, hud[:105], (int(8 * sc), int(18 * sc)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.48 * sc, (240, 244, 248), max(1, int(round(1.2 * sc))), cv2.LINE_AA,
    )
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


_INDEX_HTML = """<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>Ultra-LaViRA · SoM</title>
<style>
  body { font-family: system-ui, sans-serif; background: #11161c; color: #e6edf3; margin: 0; padding: 16px; }
  .wrap { max-width: 1120px; margin: 0 auto; display: flex; gap: 18px; flex-wrap: wrap; }
  .img-col { flex: 1 1 600px; }
  .side-col { flex: 1 1 320px; }
  img { width: 100%; border-radius: 8px; border: 1px solid #30363d; display: block; }
  .status { margin-bottom: 10px; padding: 10px 12px; background: #161b22; border-radius: 6px; border: 1px solid #30363d; font-size: 14px; }
  .btn-row { display: flex; gap: 8px; margin-bottom: 12px; flex-wrap: wrap; }
  button { cursor: pointer; padding: 8px 12px; border-radius: 6px; border: 1px solid #30363d; background: #21262d; color: #e6edf3; font-size: 14px; }
  button:hover { background: #30363d; }
  button.primary { background: #238636; border-color: #2ea043; }
  button.danger { background: #9e2a2b; border-color: #c94a4a; }
  .obj-card { display: flex; justify-content: space-between; align-items: center; padding: 8px 10px; margin-bottom: 8px;
              background: #161b22; border: 1px solid #30363d; border-radius: 6px; }
  .obj-card.sel { border-color: #ff2daa; }
  .badge { font-size: 12px; padding: 2px 6px; border-radius: 4px; background: #30363d; margin-left: 6px; }
  .badge.ok { background: #1b4332; color: #74c69d; }
  .badge.rim { background: #4a3511; color: #ffd166; }
  .badge.no { background: #3a2426; color: #f28482; }
</style>
</head>
<body>
<div class="wrap">
  <div class="img-col">
    <div class="status" id="status">Loading...</div>
    <img id="som" src="/som.jpg" alt="SoM view" />
  </div>
  <div class="side-col">
    <h3>Objects (Click to Grasp)</h3>
    <div class="btn-row">
      <button class="primary" onclick="sel('auto')">Auto Next</button>
      <button onclick="sel('refresh')">Refresh</button>
      <button class="danger" onclick="sel('quit')">Stop &amp; Home</button>
    </div>
    <div id="list"></div>
  </div>
</div>
<script>
function sel(val) {
  fetch('/select?mark=' + encodeURIComponent(val), {method: 'POST'}).then(r => r.json()).then(() => refresh());
}
function esc(s) {
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}
function refresh() {
  fetch('/state').then(r => r.json()).then(st => {
    document.getElementById('status').textContent = st.status || 'Ready';
    const list = document.getElementById('list');
    list.innerHTML = '';
    (st.objs || []).forEach(o => {
      const div = document.createElement('div');
      div.className = 'obj-card' + (st.selected_mark === o.mark ? ' sel' : '');
      const cls = o.graspable ? (o.grasp_mode === 'rim' ? 'rim' : 'ok') : 'no';
      const mode = o.graspable ? (o.grasp_mode || 'body') : (o.skip_reason || 'ungraspable');
      div.innerHTML = '<div><strong>#' + o.mark + ' ' + esc(o.name) + '</strong>' +
        '<span class="badge ' + cls + '">' + esc(mode) + '</span>' +
        '<div style="font-size:12px;color:#8b949e">' + esc(o.size_mm.join('x')) + ' mm</div></div>' +
        '<button ' + (o.graspable ? '' : 'disabled') + ' onclick="sel(' + o.mark + ')">Pick #' + o.mark + '</button>';
      list.appendChild(div);
    });
  }).catch(() => {});
  document.getElementById('som').src = '/som.jpg?t=' + Date.now();
}
setInterval(refresh, 700);
refresh();
</script>
</body>
</html>
"""


class _ReuseTCPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class SomWebServer:
    """Lightweight stdlib HTTP SoM live viewer & click-to-grasp server."""

    def __init__(self, host: str = "0.0.0.0", port: int = 8780, cams: dict | None = None):
        self.host = host
        self.requested_port = int(port)
        self.port = int(port)
        self._cams = cams or {}
        self._lock = threading.Lock()
        self._jpg: bytes = b""
        self._live_cache: dict[str, tuple[float, bytes]] = {}
        self._state: dict = {"status": "initializing", "objs": [], "selected_mark": None, "t": 0.0}
        self._queue: queue.Queue = queue.Queue()
        self._srv = None
        self._thr = None

    def _get_cam_jpg(self, cam_name: str, max_w: int = 960, quality: int = 80, min_dt: float = 0.08) -> bytes:
        cam = self._cams.get(cam_name)
        if cam is None:
            return b""
        now = time.monotonic()
        with self._lock:
            cached = self._live_cache.get(cam_name)
            if cached is not None and (now - cached[0]) < min_dt:
                return cached[1]
        try:
            fr = cam.read()
            rgb = fr.get("color") if isinstance(fr, dict) else None
            if rgb is None:
                return b""
            arr = np.asarray(rgb, np.uint8)[..., :3]
            h, w = arr.shape[:2]
            if w > max_w:
                nh = max(1, int(round(h * max_w / float(w))))
                arr = cv2.resize(arr, (max_w, nh), interpolation=cv2.INTER_AREA)
            bgr = cv2.cvtColor(np.ascontiguousarray(arr), cv2.COLOR_RGB2BGR)
            ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
            if not ok:
                return b""
            data = enc.tobytes()
            with self._lock:
                self._live_cache[cam_name] = (now, data)
            return data
        except Exception:   # noqa: BLE001
            with self._lock:
                cached = self._live_cache.get(cam_name)
                return cached[1] if cached is not None else b""

    def start(self):
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def _send(self, code: int, ctype: str, body: bytes):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                u = urlparse(self.path)
                if u.path in ("/", "/index.html"):
                    self._send(200, "text/html; charset=utf-8", _INDEX_HTML.encode("utf-8"))
                elif u.path == "/som.jpg":
                    with parent._lock:
                        data = parent._jpg
                    if not data:
                        self._send(204, "image/jpeg", b"")
                    else:
                        self._send(200, "image/jpeg", data)
                elif u.path == "/head_live.jpg":
                    data = parent._get_cam_jpg("cam_head", max_w=960, quality=80)
                    if not data:
                        self._send(204, "image/jpeg", b"")
                    else:
                        self._send(200, "image/jpeg", data)
                elif u.path == "/wrist.jpg":
                    data = parent._get_cam_jpg("cam_right_wrist", max_w=640, quality=80)
                    if not data:
                        self._send(204, "image/jpeg", b"")
                    else:
                        self._send(200, "image/jpeg", data)
                elif u.path == "/state":
                    with parent._lock:
                        payload = json.dumps(parent._state).encode("utf-8")
                    self._send(200, "application/json", payload)
                elif u.path == "/select":
                    qs = parse_qs(u.query)
                    val = (qs.get("mark") or [None])[0]
                    if val is None:
                        self._send(400, "application/json", b'{"ok":false,"error":"missing mark"}')
                        return
                    parent.submit_selection(val)
                    self._send(200, "application/json", json.dumps({"ok": True, "mark": val}).encode("utf-8"))
                else:
                    self._send(404, "text/plain", b"not found")

            def do_POST(self):
                u = urlparse(self.path)
                if u.path != "/select":
                    self._send(404, "text/plain", b"not found")
                    return
                qs = parse_qs(u.query)
                val = (qs.get("mark") or [None])[0]
                if val is None:
                    n = int(self.headers.get("Content-Length") or 0)
                    raw = self.rfile.read(n) if n > 0 else b""
                    try:
                        val = (json.loads(raw.decode("utf-8")) or {}).get("mark") if raw else None
                    except Exception:   # noqa: BLE001
                        val = None
                if val is None:
                    self._send(400, "application/json", b'{"ok":false,"error":"missing mark"}')
                    return
                parent.submit_selection(val)
                self._send(200, "application/json", json.dumps({"ok": True, "mark": val}).encode("utf-8"))

        self._srv = _ReuseTCPServer((self.host, self.requested_port), Handler)
        self.port = int(self._srv.server_address[1])
        self._thr = threading.Thread(target=self._srv.serve_forever, daemon=True, name="som_web")
        self._thr.start()
        return self

    def update(self, som_rgb: np.ndarray, objs: list[dict], status: str = "", selected_mark: int | None = None):
        bgr = cv2.cvtColor(np.ascontiguousarray(np.asarray(som_rgb, np.uint8)[..., :3]), cv2.COLOR_RGB2BGR)
        ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        summary_objs = [
            {
                "mark": int(o.get("mark", 0)),
                "id": str(o.get("id", "")),
                "name": html.unescape(str(o.get("name", "obj"))),
                "graspable": bool(o.get("graspable", False)),
                "grasp_mode": o.get("grasp_mode"),
                "skip_reason": o.get("skip_reason"),
                "size_mm": [round(float(v) * 2000.0, 1) for v in o["half"]] if o.get("half") else [],
            }
            for o in objs
        ]
        with self._lock:
            if ok:
                self._jpg = enc.tobytes()
            self._state = {
                "status": str(status),
                "selected_mark": selected_mark,
                "objs": summary_objs,
                "t": time.time(),
            }

    def submit_selection(self, val):
        self._queue.put(str(val).strip().lower())

    def clear_pending(self):
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def poll_selection(self) -> str | None:
        try:
            return self._queue.get_nowait()
        except queue.Empty:
            return None

    def wait_selection(self, timeout: float | None = None) -> str | None:
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def stop(self):
        if self._srv is not None:
            try:
                self._srv.shutdown()
                self._srv.server_close()
            except Exception:   # noqa: BLE001
                pass
            self._srv = None
