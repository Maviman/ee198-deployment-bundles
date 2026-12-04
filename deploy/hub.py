"""Arena hub: collects telemetry from the vision service and the controller,
raises alerts, logs every run, and serves the live dashboard.

Runs on the control Orin (stdlib only, any python3). Nothing on the control
path depends on it: it is fed by fire-and-forget UDP, so a hung dashboard can
never slow a pose frame or a command.

    python3 deploy/hub.py --preview http://<vision-host>:8090 --control-port 9872

    GET  /                 the dashboard
    GET  /api/state        everything, as JSON (the terminal monitor polls this)
    GET  /video.mjpg       the camera, proxied from the vision Orin (one upstream
                           connection however many people are watching); each part
                           carries X-Frame-Time (unix ms) so a viewer can measure lag
    GET  /feed/<i>.mjpg    the i-th --feeds camera (portable_orin_perception/tools/
                           camera_feeds.py on the vision Orin: the cameras the vision
                           service does not use), relayed the same way; each part also
                           carries X-Tags, the tags found in THAT frame. /api/state's
                           "feeds" says which are up, with each camera's name and mode.
    POST /api/stop         disarm: every car gets E-stop on the next packet.
                           Open to anyone who can reach the page: stopping is
                           always safe.
    POST /api/arm          ARM (the dashboard's START). Deliberately narrow, because
    POST /api/init         arming used to be `arena go` from a terminal only and this
                           page listens on the whole network:
                             - only a browser ON THIS MACHINE (the control Orin) is
                               served; anyone else gets 403 (STOP stays open to all);
                             - the request must carry `X-Arena: control`, which a
                               hostile web page cannot add without a CORS preflight
                               this server never answers, and a foreign Origin is refused;
                             - /api/arm re-checks readiness HERE (see readiness()), and
                               refuses unless everything is green;
                             - an armed run has a watchdog (run_watchdog): it disarms on
                               its own at the time cap, when the car leaves the arena, or
                               when the pose feed is lost, so a lost car cannot resume
                               driving by itself when it reappears.
                           /api/init runs `<--arena-cli> up`: brings up the car WiFi
                           (hotspot), links the cars that answer (a missing one gets a
                           silent slot and START waits for it) and starts whatever is not
                           running, cars DISARMED.
    POST /api/fleet        APPLY in the fleet menu, same rules as /api/init: body
                           {"pursuers": N, "model": "models/<name>"} runs `arena fleet
                           --pursuers N --model M`, then `arena up --restart`.
    POST /api/manual       MANUAL DRIVE, same rules as /api/arm's caller check: body
                           {"thr": t, "steer": s, "car": i}; the controller drives that car
                           while the page keeps sending (0.3 s deadman), never while armed.
    POST /api/manual_off   end manual drive (E-stop). STOP also ends it.
    POST /api/flash        FLASH CAR, same rules as /api/init: `<--arena-cli> flash --usb`
                           (the one ESP32 on this Orin's USB), then `arena up`.
    POST /api/scan         CALIBRATE, same rules as /api/init: `<--arena-cli> scan
                           --tune-exposure` (the shortest exposure the light allows,
                           so a moving car's tag does not smear; then the corner fit) (it
                           disarms first), then `arena up --no-cars` to restore the camera
                           service (no car WiFi; a running controller keeps its cars).
    GET  /api/scan.png     the annotated snapshot of the latest scan.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import signal
import socket
import subprocess
import threading
import time
import urllib.request
from urllib.parse import urlparse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Alert thresholds. Budget numbers come from the training-side robustness
# grid: ~0.1 s camera->command is the policy's tolerance, 0.2 s collapses it.
BUDGET_TOTAL_MS = 100.0
# A 3-car commander (rc16_hive_*) spends ~40 ms p50 / 60-70 ms p95 of CPU per tick on
# top of ~47 ms of camera, so it cannot meet 100 ms; it was trained with 0.1 s of
# delay in half its episodes. Operator's call (2026-12-03): 150 ms for those models.
BUDGET_TOTAL_MS_3CAR = 150.0


def budget_total_ms(n: int) -> float:
    """The camera->command p95 budget for a session of n cars (Hub.n_cars)."""
    return BUDGET_TOTAL_MS_3CAR if n >= 3 else BUDGET_TOTAL_MS
WARN_VISION_P95_MS = 50.0
WARN_VIS_PCT = 95.0
WARN_DRIFT_PX = 8.0
WARN_RTT_MS = 40.0
WARN_RSSI = -75
WARN_TEMP_C = 85.0
READY_ACK_S = 0.5            # a car's last ACK must be this fresh to arm
READY_VIS_PCT = 90.0         # a tag must be seen in this share of recent frames to arm
START_MARGIN_M = 0.065       # the car must start this far inside the arena edge
EDGE_FACING_M = 0.70         # beyond this radius the car must face inward to arm
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def usb_esp_ports() -> list[str]:
    """ESP32 boards on this machine's USB (same globs as deploy/arena.py)."""
    d = Path("/dev/serial/by-id")
    if not d.is_dir():
        return []
    globs = ("usb-Silicon_Labs_CP210*", "usb-Espressif*", "usb-1a86_*", "usb-FTDI_*")
    return sorted(str(p) for g in globs for p in d.glob(g))


def probe_board(path: str, timeout_s: float = 1.2) -> int | None:
    """The CAR_INDEX a car board on USB reports to {"probe": 1}, or None. Opening the port with
    pyserial's defaults does not reset the board, and a probe never touches the motors."""
    try:
        import serial
    except ImportError:
        return None
    try:
        with serial.Serial(path, 115200, timeout=0.1) as port:
            time.sleep(0.2)
            port.reset_input_buffer()
            port.write(b'{"probe":1}\n')
            buf, end = b"", time.time() + timeout_s
            while time.time() < end:
                buf += port.read(512)
                for line in buf.split(b"\n"):
                    if line.startswith(b'{"car"'):
                        try:
                            return int(json.loads(line)["car"])
                        except (ValueError, KeyError, TypeError):
                            pass
    except (OSError, ValueError) as exc:          # serial.SerialException is an OSError
        _ = exc
    return None


def find_arena_cli() -> str:
    """The `arena` script whose site config (deploy/arena.local.conf) this deployment uses:
    the checkout this hub runs from or, when that is a git worktree, the checkout that owns
    the worktree. Empty when neither has one (the INITIALIZE button is then off)."""
    roots = [HERE.parent]
    try:
        common = subprocess.run(["git", "-C", str(HERE), "rev-parse", "--path-format=absolute",
                                 "--git-common-dir"], capture_output=True, text=True, timeout=5).stdout.strip()
        if common:
            roots.append(Path(common).parent)
    except (OSError, subprocess.SubprocessError):
        pass
    for root in roots:
        if (root / "arena").is_file() and (root / "deploy" / "arena.local.conf").is_file():
            return str(root / "arena")
    return ""


def is_local(addr: str) -> bool:
    """True when ``addr`` is an address of THIS machine (loopback or one of its own
    IPs): you cannot bind a socket to an address that is not yours."""
    ip = addr.split("%")[0]
    if ip.startswith("::ffff:"):
        ip = ip[7:]
    if ip.startswith("127.") or ip == "::1":
        return True
    try:
        s = socket.socket(socket.AF_INET6 if ":" in ip else socket.AF_INET, socket.SOCK_DGRAM)
    except OSError:
        return False
    try:
        s.bind((ip, 0))
        return True
    except OSError:
        return False
    finally:
        s.close()


class Hub:
    def __init__(self, args) -> None:
        self.args = args
        self.lock = threading.Lock()
        self.latest: dict[str, dict] = {}
        self.rx_at: dict[str, float] = {}
        self.series: deque = deque(maxlen=600)          # (wall, total_ms, vision_ms) ~60 s
        self.trails: dict[str, deque] = {}
        self.counters_prev: dict = {}
        self.events: deque = deque(maxlen=40)            # human-readable state changes
        self._last_state = None
        self.started = time.time()
        run_dir = Path(args.run_dir).expanduser() / time.strftime("%Y%m%d-%H%M%S")
        run_dir.mkdir(parents=True, exist_ok=True)
        self.run_dir = run_dir
        self.log_fh = open(run_dir / "telemetry.jsonl", "a", encoding="utf-8", buffering=1)
        self._last_vision_log = 0.0
        # camera proxy
        self.jpeg: bytes | None = None
        self.jpeg_seq = 0
        self.jpeg_at = 0.0          # when the newest frame reached the hub (unix s)
        self.jpeg_cond = threading.Condition()
        self.viewers = 0
        self._proxy_thread: threading.Thread | None = None
        # the other cameras (camera_feeds.py on the vision Orin), each relayed on its own
        self.feeds = [FeedRelay(u) for u in str(getattr(args, "feeds", "") or "").split(",") if u.strip()]
        # operator-started runs (the dashboard's START): see readiness() / run_watchdog()
        self.run = {"armed_at": None, "cap_s": float(getattr(args, "run_cap_s", 120.0)),
                    "halt_reason": None, "halt_at": None}
        self._watch_gen = 0
        # the dashboard's INITIALIZE (`arena up`) and CALIBRATE (`arena scan`): ONE job at a
        # time, since both take the camera; "kind" says which is in the slot
        self.init_lock = threading.Lock()
        self.init_job = {"kind": None, "running": False, "started": None, "finished": None, "ok": None,
                         "rc": None, "lines": [], "summary": [], "args": [],
                         "step": None, "step_started": None}
        # the dashboard's fleet menu: `arena fleet --json` (current model, car count, installed
        # models), refreshed in the background and after every job
        self.fleet: dict = {}
        self._bench_seen = None          # the USB board the bench check last acted on
        self._bench_lock = threading.Lock()
        self._bench_index: dict[str, int | None] = {}   # realpath -> CAR_INDEX it reported
        if getattr(args, "arena_cli", ""):
            threading.Thread(target=self._fleet_thread, daemon=True).start()
            threading.Thread(target=self._bench_thread, daemon=True).start()
        # where `arena scan` leaves its annotated snapshot: copied next to the arena CLI when
        # the camera is on the other Orin, written to ~/.arena/scan when it is on this one
        cli = getattr(args, "arena_cli", "")
        self.scan_pngs = ([Path(cli).resolve().parent / "arena_scan.png"] if cli else []) \
            + [Path.home() / ".arena" / "scan" / "latest.png"]

    def event(self, text: str) -> None:
        self.events.append((time.strftime("%H:%M:%S"), text))

    # ------------------------------------------------------------- telemetry
    def ingest(self, msg: dict) -> None:
        src = msg.get("src")
        if src not in ("vision", "control"):
            return
        now = time.time()
        with self.lock:
            self.latest[src] = msg
            self.rx_at[src] = now
            if src == "vision":
                for v in msg.get("vehicles", []):
                    if v.get("x") is None:
                        continue
                    tr = self.trails.setdefault(str(v["id"]), deque(maxlen=150))
                    last = next((q for q in reversed(tr) if q is not None), None)
                    if last is not None and abs(last[0] - v["x"]) + abs(last[1] - v["y"]) > 0.3:
                        tr.append(None)          # a jump (car lifted / re-placed): break the line
                    tr.append((round(v["x"], 3), round(v["y"], 3)))
            else:
                tot = (msg.get("lat_ms") or {}).get("total") or {}
                vis = (msg.get("lat_ms") or {}).get("vision") or {}
                if tot:
                    self.series.append((round(now, 2), tot.get("p50"), vis.get("p50")))
                state = f"{msg.get('state')}/{'ARMED' if msg.get('armed') else 'disarmed'}"
                if state != self._last_state:
                    self.events.append((time.strftime("%H:%M:%S"), f"controller {state}"
                                        + (f" ({msg.get('stall_reason')})" if msg.get("state") == "STALLED" else "")))
                    self._last_state = state
        # Log controller ticks in full; vision at ~2 Hz and without the pixel dump.
        if src == "vision":
            if now - self._last_vision_log < 0.5:
                return
            self._last_vision_log = now
            msg = {k: v for k, v in msg.items() if k != "dets"}
        try:
            self.log_fh.write(json.dumps(msg, separators=(",", ":")) + "\n")
        except (OSError, ValueError):
            pass

    def udp_loop(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind(("0.0.0.0", self.args.telemetry_port))
        while True:
            try:
                raw, _ = sock.recvfrom(65535)
                self.ingest(json.loads(raw.decode("utf-8")))
            except (ValueError, UnicodeDecodeError):
                continue
            except OSError:
                time.sleep(0.05)

    # ---------------------------------------------------------------- alerts
    def alerts(self) -> list[dict]:
        out: list[dict] = []
        now = time.time()

        def add(level, text):
            out.append({"level": level, "text": text})

        v, c = self.latest.get("vision"), self.latest.get("control")
        for name, msg in (("vision service", v), ("controller", c)):
            age = now - self.rx_at.get("vision" if name.startswith("vision") else "control", 0)
            if msg is None:
                add("warn", f"{name}: no telemetry yet")
            elif age > 2.0:
                add("error", f"{name}: silent for {age:.0f} s (crashed or stopped?)")
        if v and now - self.rx_at.get("vision", 0) <= 2.0:
            cfg_fps = float((v.get("mode") or "0@0").split("@")[-1] or 0)
            if v.get("status", "").startswith("stalled") or "lost" in v.get("status", ""):
                add("error", f"camera: {v.get('status')}")
            elif cfg_fps and v.get("fps", 0) < 0.85 * cfg_fps:
                add("warn", f"camera running {v.get('fps')} fps of {cfg_fps:g} configured")
            lat = (v.get("ms") or {}).get("lat") or {}
            if lat.get("p95", 0) > WARN_VISION_P95_MS:
                add("warn", f"perception latency p95 {lat['p95']:.0f} ms (> {WARN_VISION_P95_MS:.0f})")
            for veh in v.get("vehicles", []):
                if veh.get("vis", 100) < WARN_VIS_PCT:
                    add("warn" if veh["vis"] > 50 else "error",
                        f"{veh['role']} (tag {veh['id']}) seen in only {veh['vis']:.0f}% of frames")
            for vid, count in (v.get("duplicates") or {}).items():
                add("error", f"{count} copies of tag {vid} in view: a spare printed tag? "
                             "Identity is ambiguous whenever the car's window meets it")
            if v.get("drift_px") is not None and v["drift_px"] > WARN_DRIFT_PX:
                add("error", f"corner tags moved {v['drift_px']:.0f} px since calibration: "
                             "camera bumped? run `arena scan`")
            rej = v.get("rejected") or {}
            prev = self.counters_prev.get("rejected", {})
            new = {k: rej.get(k, 0) - prev.get(k, 0) for k in rej}
            if any(n > 0 for n in new.values()):
                self.counters_prev["rejected_recent"] = (now, new)
            recent = self.counters_prev.get("rejected_recent")
            if recent and now - recent[0] < 5.0:
                add("warn", "rejected implausible detections: "
                    + ", ".join(f"{k} {n}" for k, n in recent[1].items() if n))
            self.counters_prev["rejected"] = rej
            host = v.get("host") or {}
            if host.get("clocks_pinned") is False:
                add("warn", f"vision Orin clocks not pinned ({host.get('cpu_ghz')}/"
                            f"{host.get('cpu_max_ghz')} GHz): run `arena tune`")
            if host.get("temp_c", 0) > WARN_TEMP_C:
                add("warn", f"vision Orin at {host['temp_c']} C ({host.get('temp_zone')}): throttling risk")
            if v.get("decode_errors"):
                add("warn", f"{v['decode_errors']} corrupt camera frames (USB cable/hub?)")
        if c and now - self.rx_at.get("control", 0) <= 2.0:
            if c.get("state") == "STALLED":
                add("error", f"pose feed stalled: {c.get('stall_reason')}; cars E-stopped")
            tot = (c.get("lat_ms") or {}).get("total") or {}
            if tot.get("p95", 0) > budget_total_ms(self.n_cars(c)):
                add("error", f"camera->command p95 {tot['p95']:.0f} ms is over the "
                             f"{budget_total_ms(self.n_cars(c)):.0f} ms budget")
            if c.get("bad_frames"):
                add("warn", f"{c['bad_frames']} malformed pose frames skipped")
            n_model = self.n_cars(c)
            if len(c.get("cars") or []) < n_model:
                add("error", f"the model drives {n_model} cars but only {len(c.get('cars') or [])} "
                             "car address(es) are configured: list every car in [fleet] esp")
            for car in c.get("cars", []):
                if car.get("ack_age_s") is None:
                    add("error", f"{self.car(car['idx'])} ({car['addr']}) has never answered")
                elif car["ack_age_s"] > 1.0:
                    add("error", f"{self.car(car['idx'])} silent for {car['ack_age_s']:.1f} s")
                else:
                    if car.get("rtt_ms") and car["rtt_ms"] > WARN_RTT_MS:
                        add("warn", f"{self.car(car['idx'])} radio round trip {car['rtt_ms']:.0f} ms")
                    if car.get("rssi") is not None and car["rssi"] < WARN_RSSI:
                        add("warn", f"{self.car(car['idx'])} weak WiFi ({car['rssi']} dBm)")
                    if car.get("slot") is False:
                        add("error", f"{self.car(car['idx'])} finds no command at its CAR_INDEX")
            # The camera service tracks its own car count (`--pursuers`): one left over from
            # another fleet sends frames the controller rejects, which looked like a minor warning.
            n_vis = sum(1 for x in ((v or {}).get("vehicles") or []) if str(x.get("role", "")).startswith("P"))
            if n_vis and n_vis != n_model and now - self.rx_at.get("vision", 0) <= 2.0:
                add("error", f"the camera service tracks {n_vis} car(s) but the controller drives "
                             f"{n_model}: press APPLY in the fleet menu (restarts both)")
        return out

    def state(self, client_local: bool = False) -> dict:
        now = time.time()
        with self.lock:
            ready = self.readiness()
            run = dict(self.run)
            run["remaining_s"] = (None if run["armed_at"] is None
                                  else max(0.0, round(run["cap_s"] - (now - run["armed_at"]), 1)))
            return {
                "now": now, "hub_up_s": round(now - self.started),
                "vision": self.latest.get("vision"), "control": self.latest.get("control"),
                "age": {k: round(now - t, 2) for k, t in self.rx_at.items()},
                "alerts": self.alerts(),
                "series": list(self.series)[-300:],
                "trails": {k: list(v) for k, v in self.trails.items()},
                "events": list(self.events)[-12:],
                "run_dir": str(self.run_dir),
                "preview": bool(self.args.preview),
                "feeds": [{"i": i, "up": f.up, "info": f.info} for i, f in enumerate(self.feeds)],
                # the START / INITIALIZE buttons: who may press them, and whether they would work
                "can_control": bool(client_local),
                "can_init": bool(getattr(self.args, "arena_cli", "")),
                "usb_esp": [Path(p).name for p in usb_esp_ports()],
                "bench": self.bench_state(),
                "ready": ready, "run": run, "init": dict(self.init_job, lines=self.init_job["lines"][-14:]),
                "fleet": self.fleet,
                "scan_png": (lambda q: q.stat().st_mtime if q else None)(self.scan_png()),
            }

    # ---------------------------------------------------------------- control
    def _ctl(self, cmd: str, **fields) -> dict:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.settimeout(1.0)
        try:
            s.sendto(json.dumps({"cmd": cmd, **fields}).encode("utf-8"), ("127.0.0.1", self.args.control_port))
            return json.loads(s.recvfrom(1024)[0].decode("utf-8"))
        except (OSError, ValueError) as exc:
            return {"error": f"controller did not answer ({exc}); if it is not running the "
                             "cars are already in failsafe"}
        finally:
            s.close()

    def disarm(self) -> dict:
        return self._ctl("disarm")

    def manual(self, body) -> tuple[int, dict]:
        """MANUAL DRIVE: one command for one car, passed to the controller, which drives it
        until the page stops refreshing (its own 0.3 s deadman). Refused while armed."""
        body = body if isinstance(body, dict) else {}

        def num(k):
            try:
                v = float(body.get(k, 0.0))
            except (TypeError, ValueError):
                return 0.0
            return 0.0 if v != v else max(-1.0, min(1.0, v))
        try:
            car = int(body.get("car", 0) or 0)
        except (TypeError, ValueError):
            car = 0
        reply = self._ctl("manual", thr=num("thr"), steer=num("steer"), car=car)
        return (409 if "error" in reply else 200), reply

    def manual_off(self) -> tuple[int, dict]:
        return 200, self._ctl("manual_off")

    def readiness(self) -> dict:
        """Everything that must be true before a START is accepted. Judged here, from the
        live telemetry, so the page cannot talk the hub into arming a system that is not
        ready (the button merely mirrors this). Caller holds self.lock or is single-threaded."""
        now = time.time()
        checks: list[dict] = []

        def chk(name, ok, detail="", advisory=False):
            # advisory: shown (amber on the page) but never blocks START
            checks.append({"name": name, "ok": bool(ok), "detail": detail, "advisory": advisory})

        c, v = self.latest.get("control"), self.latest.get("vision")
        c_age = now - self.rx_at.get("control", 0)
        v_age = now - self.rx_at.get("vision", 0)
        c_ok = c is not None and c_age < 1.0
        v_ok = v is not None and v_age < 1.0
        chk("controller telemetry is live", c_ok, "" if c_ok else "no controller telemetry (run INITIALIZE)")
        # "streaming (synthetic)" is `arena sim`'s rendered camera: a rehearsal must be able to START
        chk("camera service is live", v_ok and v.get("status") in ("streaming", "streaming (synthetic)"),
            "" if v_ok else "no vision telemetry (run INITIALIZE)")
        armed = bool(c and c.get("armed"))
        chk("controller is RUNNING and disarmed", c_ok and c.get("state") == "RUNNING" and not armed,
            "" if not c_ok else f"{c.get('state')}{' (armed)' if armed else ''}"
            + (f": {c.get('stall_reason')}" if c.get("state") == "STALLED" else ""))
        seen_ok, seen_txt = False, "no vision data"
        if v_ok:
            veh = v.get("vehicles") or []
            bad = []
            for x in veh:
                if not x.get("seen"):
                    bad.append(x["role"] + " not seen")
                elif x.get("vis", 100) < READY_VIS_PCT:
                    bad.append("%s seen in only %.0f%% of frames" % (x["role"], x.get("vis", 0)))
            seen_ok, seen_txt = bool(veh) and not bad, ", ".join(bad)
        chk("car and evader both seen", seen_ok, seen_txt)
        cars = (c or {}).get("cars") or []
        n_model = self.n_cars(c)
        bad_cars = [f"car {x['idx']}" for x in cars
                    if x.get("ack_age_s") is None or x["ack_age_s"] > READY_ACK_S or x.get("slot") is False]
        short = len(cars) < n_model         # a slot with no address: that car would never move
        why = [", ".join(bad_cars) + " silent"] if bad_cars else []
        if not c_ok:
            why = [f"no controller yet: INITIALIZE links the {n_model} car(s)"]
        elif short:
            why.append(f"the model drives {n_model} cars but only {len(cars)} linked "
                       "(list every car in [fleet] esp, CAR_INDEX order)")
        chk("every car link is answering", c_ok and bool(cars) and not bad_cars and not short,
            "; ".join(why) if why else ("" if cars else "no cars linked"))
        p95 = (((c or {}).get("lat_ms") or {}).get("total") or {}).get("p95")
        chk("camera to command latency within budget", p95 is not None and p95 < budget_total_ms(n_model),
            "" if p95 is None else f"p95 {p95:.0f} ms of {budget_total_ms(n_model):.0f}")
        errs = [a["text"] for a in self.alerts() if a["level"] == "error"]
        chk("no error alerts", not errs, "; ".join(errs[:3]))

        poses = (c or {}).get("poses")
        if c_ok and poses and poses.get("pursuers"):
            ex, ey = poses["evader"][0], poses["evader"][1]
            hw, hh = ((v or {}).get("arena") or [0.915, 0.915])[:2]
            many = len(poses["pursuers"]) > 1
            name = (lambda i: f"{self.car(i)} " if many else "")
            outside, outward = [], []
            for i, (qx, qy, qh) in enumerate(poses["pursuers"]):
                if not (abs(qx) < hw - START_MARGIN_M and abs(qy) < hh - START_MARGIN_M):
                    outside.append(f"{name(i)}at ({qx:.2f}, {qy:.2f})")
                if max(abs(qx), abs(qy)) >= EDGE_FACING_M and (qx * math.cos(qh) + qy * math.sin(qh)) >= 0:
                    outward.append(f"{name(i)}at ({qx:.2f}, {qy:.2f})")
            px, py, h = poses["pursuers"][0]
            chk("car starts inside the arena", not outside,
                "; ".join(outside) if outside else "; ".join(
                    f"{name(i)}at ({q[0]:.2f}, {q[1]:.2f})" for i, q in enumerate(poses["pursuers"])))
            # Advisory only (operator's call, 2026-11-18): any start pose is allowed. A car facing
            # out near the tape may drive out first; the run watchdog disarms it at the edge.
            chk("car faces inward if it starts near an edge", not outward,
                "" if not outward else
                "; ".join(outward) + " facing outward: allowed, the watchdog stops it at the tape",
                advisory=True)
            cmd = c.get("cmd") or [0.0, 0.0]
            ang = (math.atan2(ey - py, ex - px) - h + math.pi) % (2 * math.pi) - math.pi
            ok_sign = abs(ang) < math.radians(30) or abs(cmd[1]) < 0.2 or ((cmd[1] > 0) == (ang > 0))
            # A 3-car commander steers each car to its play's target (a flank, a cut-off, a
            # regroup point), not at the evader, so this test cannot judge it: shown, not blocking.
            # The calibration it guards is shared, so a 1-car model still checks the frame.
            chk("steering sign agrees with the evader's side (frame not mirrored)", ok_sign,
                "" if ok_sign else f"evader is {abs(math.degrees(ang)):.0f} deg to the "
                                   f"{'left' if ang > 0 else 'right'} but the policy steers "
                                   f"{'left' if cmd[1] > 0 else 'right'}"
                                   + (": a 3-car play steers to its own target, not blocking" if n_model > 1
                                      else ": mirrored calibration?"),
                advisory=n_model > 1)
        else:
            chk("car and evader poses are flowing", False, "no poses yet")
        return {"ok": all(x["ok"] or x.get("advisory") for x in checks), "checks": checks,
                "hold_radius": (c or {}).get("hold_radius"), "budget_ms": budget_total_ms(n_model)}

    def arm(self) -> tuple[int, dict]:
        """START: arm only if readiness() is green, then watch the run."""
        with self.lock:
            r = self.readiness()
        if not r["ok"]:
            return 409, {"error": "not ready: " + "; ".join(
                f"{x['name']}" + (f" ({x['detail']})" if x["detail"] else "") for x in r["checks"] if not x["ok"]),
                "checks": r["checks"]}
        reply = self._ctl("arm")
        if reply.get("armed") is not True:
            return 502, {"error": reply.get("error") or f"controller did not arm: {reply}"}
        self.run.update(armed_at=time.time(), halt_reason=None, halt_at=None, parked=[])
        self._watch_gen += 1
        threading.Thread(target=self.run_watchdog, args=(self._watch_gen,), daemon=True).start()
        self.event(f"START pressed: ARMED, auto-stop after {self.run['cap_s']:g} s")
        return 200, reply

    def run_watchdog(self, gen: int) -> None:
        """Supervises one operator-started run and disarms on its own: at the time cap, when
        the car leaves the arena, or when the pose feed is lost (the controller has already
        E-stopped; it would resume driving by itself when poses return, which for a car that
        was lost is not what an operator expects, so the run ends instead).

        With several cars, one that crosses the tape is PARKED (stopped for the rest of the
        run) and the others play on; the run ends when every car is parked. Ending the run
        for one car E-stopped all of them, and an E-stop only lets go of the motor: the cars
        still heading for the tape coasted out after it (operator's report, 2026-12-03)."""
        t0, bad_since, reason, parked = time.time(), None, None, set()
        idle_since = None                # every car parked or with its tag lost (none can move)
        while gen == self._watch_gen:
            time.sleep(0.1)
            now = time.time()
            c, v = self.latest.get("control"), self.latest.get("vision")
            if c is None or now - self.rx_at.get("control", 0) > 1.0:
                reason = "controller telemetry lost"
            elif now - t0 >= self.run["cap_s"]:
                reason = f"time cap reached ({self.run['cap_s']:g} s)"
            elif not c.get("armed"):
                if now - t0 > 1.5:                       # telemetry lags the arm by a tick or two
                    self.run.update(armed_at=None, halt_reason="disarmed (STOP / arena halt)", halt_at=now)
                    self.event("run ended: disarmed (STOP / arena halt)")
                    return
            else:
                poses = c.get("poses") or {}
                hw, hh = ((v or {}).get("arena") or [0.915, 0.915])[:2]
                cars = poses.get("pursuers") or []
                for i, q in enumerate(cars):
                    if i in parked or not (abs(q[0]) > hw + 0.005 or abs(q[1]) > hh + 0.005):
                        continue
                    if len(cars) == 1:
                        reason = f"car left the arena ({q[0]:.2f}, {q[1]:.2f})"
                        continue
                    r = self._ctl("park", car=i)
                    if "error" in r or i not in (r.get("parked") or []):   # an older controller ignores it
                        reason = f"{self.car(i)} left the arena ({q[0]:.2f}, {q[1]:.2f}) and could not be parked"
                        continue
                    parked.add(i)
                    self.run["parked"] = sorted(parked)
                    self.event(f"{self.car(i)} left the arena ({q[0]:.2f}, {q[1]:.2f}): parked, "
                               + ("the other cars play on" if len(parked) < len(cars) else "no car left"))
                if cars and len(parked) == len(cars) and not reason:
                    reason = "every car left the arena"
                # A car whose tag is lost is stopped by the controller (the others play on); when
                # no car is left that can move, for longer than a tag blip, the run is over.
                lost = set(c.get("lost") or [])
                if cars and lost and len(parked | lost) >= len(cars) and not reason:
                    idle_since = idle_since or now
                    if now - idle_since > 2.0:
                        reason = ("no car left in play: " + ", ".join(
                            f"{self.car(i)} {'parked' if i in parked else 'tag lost'}" for i in range(len(cars))))
                else:
                    idle_since = None
                if c.get("state") != "RUNNING":
                    bad_since = bad_since or now
                    if now - bad_since > 1.0:
                        # which tag dropped out: with 3 cars there are four that can
                        unseen = [x["role"] for x in ((v or {}).get("vehicles") or []) if not x.get("seen")]
                        reason = (f"pose feed lost ({c.get('stall_reason') or c.get('state')})"
                                  + (f": {', '.join(unseen)} not seen" if unseen else ""))
                else:
                    bad_since = None
            if reason:
                self.disarm(); self.disarm(); self.disarm()
                self.run.update(armed_at=None, halt_reason=reason, halt_at=time.time())
                self.event(f"run ended, DISARMED: {reason}")
                return

    def initialize(self) -> tuple[int, dict]:
        """INITIALIZE: `<arena-cli> up`. Starts what is not running, leaves the cars DISARMED."""
        return self._start_job("init")

    def flash(self) -> tuple[int, dict]:
        """FLASH CAR: `<arena-cli> flash --usb` (build the firmware, flash the one ESP32 on this
        Orin's USB, read back what it boots), then `<arena-cli> up`. Refused while armed (the
        car reboots); the board's saved settings survive."""
        if not usb_esp_ports():
            return 409, {"error": "no ESP32 on this Orin's USB: plug the car's UART port in and power it"}
        return self._start_job("flash")

    def calibrate(self) -> tuple[int, dict]:
        """CALIBRATE: `<arena-cli> scan` (disarms, stops the camera service, re-fits the arena
        frame on the vision Orin), then `<arena-cli> up` to bring the camera service back. Also
        after a FAILED scan: the operator needs the live picture to fix a tag, and START stays
        refused, because a calibration the corners no longer match raises the drift error alert.
        The job still reports the scan's failure."""
        return self._start_job("scan")

    def set_fleet(self, body) -> tuple[int, dict]:
        """APPLY in the fleet menu: `<arena-cli> fleet --pursuers N --model M` (the CLI checks
        that the model drives that many cars, then saves it), then `<arena-cli> up --restart`
        so the controller and the camera service run with it. The cars stay DISARMED."""
        body = body if isinstance(body, dict) else {}
        model, pursuers = str(body.get("model") or ""), str(body.get("pursuers") or "auto")
        if not re.fullmatch(r"models/[A-Za-z0-9_.-]+", model):
            return 400, {"error": f"not an installed model name: {model!r}"}
        if not (pursuers == "auto" or (pursuers.isdigit() and 1 <= int(pursuers) <= 9)):
            return 400, {"error": f"the car count must be 1-9 or auto, not {pursuers!r}"}
        return self._start_job("fleet", ["--pursuers", pursuers, "--model", model])

    def car(self, i: int) -> str:
        """Car slot i (CAR_INDEX, 0-based) as the operator sees it: the map's P{i+1} and its tag.
        Messages said "car 0" for P1 / tag 1, which sends the operator after the wrong car."""
        tags = (self.fleet or {}).get("tags") or []
        return f"P{i + 1}" + (f" (tag {tags[i]})" if 0 <= i < len(tags) else "")

    def n_cars(self, c) -> int:
        """How many cars this session drives: the running controller's model says (its `n`);
        before a controller reports, the fleet setting, so a 3-car fleet is never judged as 1."""
        return int((c or {}).get("n") or (self.fleet or {}).get("pursuers") or 1)

    def refresh_fleet(self) -> None:
        cli = getattr(self.args, "arena_cli", "")
        if not cli:
            return
        try:
            p = subprocess.run([cli, "fleet", "--json"], cwd=os.path.dirname(os.path.abspath(cli)) or None,
                               stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30)
            line = next((ln for ln in reversed(p.stdout.splitlines()) if ln.startswith("{")), "")
            if line:
                self.fleet = dict(json.loads(line), at=time.time())
            elif p.returncode != 0:
                self.fleet = dict(self.fleet, error=ANSI.sub("", (p.stdout + p.stderr).strip())[-300:])
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            self.fleet = dict(self.fleet, error=str(exc))

    def _fleet_thread(self) -> None:
        while True:
            self.refresh_fleet()
            time.sleep(20)

    def bench_check(self, force: bool = False) -> bool:
        """The bench ([fleet] esp = usb): the controller drives the ONE car board on this Orin's
        USB over its cable. When the board plugged in is not the one the controller drives (a car
        was swapped, or the controller is not running), run INITIALIZE, whose `arena up` puts the
        new board in the slot of its own index. Once per board; a page load (force) tries again
        after a failure. Never while a car is ARMED or driven by hand, or during another job.
        True if it started INITIALIZE."""
        if (self.fleet or {}).get("esp") != "usb":
            return False
        with self._bench_lock:
            return self._bench_check(force)

    def _cabled(self) -> tuple[dict, bool, dict[str, int]]:
        """(controller telemetry, whether it is live, {realpath of a cabled board: its slot})."""
        c = self.latest.get("control") or {}
        live = time.time() - self.rx_at.get("control", 0) < 2.0
        cabled = {os.path.realpath(str(x.get("addr", ""))[len("serial:"):].split("@")[0]): x.get("idx")
                  for x in (c.get("cars") or []) if str(x.get("addr", "")).startswith("serial:")} if live else {}
        return c, live, cabled

    def _bench_check(self, force: bool) -> bool:
        ports = usb_esp_ports()
        c, live, cabled = self._cabled()
        # Which car each board is: the controller's slot for the one it holds, a probe for the rest
        # (once per board; a page load asks again, e.g. after an `index` change on the console).
        reals = {os.path.realpath(x) for x in ports}
        for k in list(self._bench_index):
            if k not in reals or (force and k not in cabled):
                del self._bench_index[k]
        for x in ports:
            r = os.path.realpath(x)
            if r in cabled:
                self._bench_index[r] = cabled[r]
            elif r not in self._bench_index:
                self._bench_index[r] = probe_board(x)
        if len(ports) != 1:              # none, or several: the operator picks one (bench_use)
            self._bench_seen = None
            return False
        board = os.path.realpath(ports[0])
        if board in cabled:
            self._bench_seen = board
            return False
        if (board == self._bench_seen and not force) or self.init_job["running"] or \
                (live and (c.get("armed") or c.get("manual"))):
            return False
        self._bench_seen = board
        self.event(f"bench: the car board on USB ({Path(ports[0]).name[-36:]}) is not the controller's: INITIALIZE")
        return self._start_job("init")[0] == 200

    def bench_state(self) -> dict:
        """For the page: bench mode on? the boards on USB, which car each is, which one drives."""
        _c, _live, cabled = self._cabled()
        boards = []
        for x in usb_esp_ports():
            r = os.path.realpath(x)
            boards.append({"port": Path(x).name, "car": self._bench_index.get(r), "in_use": r in cabled})
        return {"on": (self.fleet or {}).get("esp") == "usb", "boards": boards}

    def bench_use(self, body) -> tuple[int, dict]:
        """The bench car menu: drive THIS board (one of several on USB), the others stay idle:
        `arena up --usb-board <port>` restarts the controller with only that one on its cable."""
        if (self.fleet or {}).get("esp") != "usb":
            return 409, {"error": "not in bench mode ([fleet] esp = usb)"}
        name = str((body or {}).get("port") or "") if isinstance(body, dict) else ""
        pick = [x for x in usb_esp_ports() if Path(x).name == name]
        if not pick:
            return 400, {"error": f"no car board {name!r} on this Orin's USB"}
        c, live, _cabled = self._cabled()
        if live and c.get("manual"):
            return 409, {"error": "a car is being driven by hand: turn MANUAL DRIVE off first"}
        self._bench_seen = os.path.realpath(pick[0])
        return self._start_job("bench", ["--usb-board", pick[0]])

    def _bench_thread(self) -> None:
        while True:
            time.sleep(2.0)
            try:
                self.bench_check()
            except Exception:       # noqa: BLE001 -- a check that failed must not kill the thread
                pass

    # kind -> (button, [(arena subcommand, time limit s, run even if an earlier step failed)]);
    # "{args}" takes the arguments the request supplied (set_fleet)
    JOBS = {"init": ("INITIALIZE", [("up", 150, False)]),
            "bench": ("USE THIS CAR", [("up {args}", 150, False)]),
            # CALIBRATE needs no car: its `up` only gives the camera back (no car WiFi), and
            # leaves a controller INITIALIZE started running with its cars
            "scan": ("CALIBRATE", [("scan --tune-exposure", 200, False), ("up --no-cars", 150, True)]),
            # build ~50 s + upload ~90 s at 115200 baud; `up` afterwards restarts a controller
            # the flash had to stop (a car on the cable), and is a no-op otherwise
            "flash": ("FLASH CAR", [("flash --usb", 420, False), ("up", 150, True)]),
            "fleet": ("APPLY", [("fleet {args}", 30, False), ("up --restart", 150, False)])}

    def _start_job(self, kind: str, extra: list[str] | None = None) -> tuple[int, dict]:
        label = self.JOBS[kind][0]
        cli = getattr(self.args, "arena_cli", "")
        if not cli:
            return 501, {"error": "this hub was started without --arena-cli (or ARENA_CLI): "
                                  f"run `./arena {self.JOBS[kind][1][0][0].split()[0]}` in a terminal instead"}
        c = self.latest.get("control")
        if c and c.get("armed") and time.time() - self.rx_at.get("control", 0) < 2.0:
            return 409, {"error": "the car is ARMED: press STOP first"}
        with self.init_lock:
            if self.init_job["running"]:
                busy = self.JOBS[self.init_job["kind"]][0]
                return 409, {"error": f"{busy} is already running"}
            self.init_job.update(kind=kind, running=True, started=time.time(), finished=None,
                                 ok=None, rc=None, lines=[], summary=[], args=list(extra or []))
        threading.Thread(target=self._run_job, args=(cli, kind), daemon=True).start()
        self.event(f"{label} pressed: " + " then ".join(
            f"arena {s[0].format(args=shlex.join(extra or []))}" for s in self.JOBS[kind][1]))
        return 200, {"started": True}

    def _run_job(self, cli: str, kind: str) -> None:
        label, steps = self.JOBS[kind]
        lines, summary, first_bad = self.init_job["lines"], self.init_job["summary"], 0
        for i, (sub, limit, always) in enumerate(steps):
            if first_bad != 0 and not always:
                break
            sub = sub.format(args=shlex.join(self.init_job.get("args") or []))
            if i:
                lines.append(f"--- arena {sub} ---")
            rc, key = None, []
            self.init_job.update(step=f"arena {sub}", step_started=time.time())
            try:
                # stdin closed: `arena scan` uses `ssh -t`, which must never wait for a keyboard.
                # PYTHONUNBUFFERED: arena.py, PlatformIO and esptool are Python, and a Python
                # writing to a pipe holds its output in an 8 KB buffer, so the page showed
                # nothing for a minute and more and every long job looked frozen (2026-11-13).
                # text mode reads '\r' as a line end too, so upload progress shows as it goes.
                p = subprocess.Popen([cli] + shlex.split(sub), cwd=os.path.dirname(os.path.abspath(cli)) or None,
                                     stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, errors="replace",
                                     env=dict(os.environ, PYTHONUNBUFFERED="1"), start_new_session=True)
                # The time limit holds even for a step that prints nothing at all, and kills the
                # step's whole process group: a child it started (ssh, pio, esptool) would keep
                # the output pipe open and hang the job after the parent alone was killed.
                killed = threading.Event()

                def overdue(p=p, killed=killed):
                    killed.set()
                    try:
                        os.killpg(p.pid, signal.SIGKILL)
                    except OSError:
                        p.kill()
                watchdog = threading.Timer(limit, overdue)
                watchdog.daemon = True
                watchdog.start()
                for line in p.stdout:
                    line = ANSI.sub("", line).rstrip()
                    if line and not line.startswith("Pseudo-terminal will not be allocated"):
                        lines.append(line[:200])
                        del lines[:-80]
                        if (line.lstrip().startswith(("[FAIL]", "[WARN]")) or "giving up" in line
                                or "board answers" in line or "flash FAILED" in line
                                or "port is busy" in line or "no ESP32 on" in line):
                            key.append(line.strip()[:200])
                watchdog.cancel()
                if killed.is_set():
                    lines.append(f"(killed: arena {sub} took longer than {limit} s)")
                rc = p.wait(timeout=10)
            except (OSError, subprocess.SubprocessError) as exc:
                lines.append(f"could not run {cli}: {exc}")
            # the verdict of each step and what it flagged: the log scrolls, this stays
            summary.append(f"arena {sub}: " + ("ok" if rc == 0 else f"FAILED (exit {rc})"))
            summary.extend("  " + k for k in key[:12])
            if rc != 0 and first_bad == 0:
                first_bad = rc
        rc = first_bad
        self.init_job.update(running=False, finished=time.time(), rc=rc, ok=(rc == 0), step=None)
        self.event(f"{label} finished: " + ("ok" if rc == 0 else f"needs attention (exit {rc})"))
        self.refresh_fleet()

    def scan_png(self) -> Path | None:
        """The newest annotated snapshot `arena scan` left behind, if any."""
        found = [p for p in self.scan_pngs if p.is_file()]
        return max(found, key=lambda p: p.stat().st_mtime) if found else None

    # ------------------------------------------------------------ video proxy
    def _proxy(self) -> None:
        """One upstream MJPEG connection to the vision Orin, alive while anyone watches."""
        url = self.args.preview.rstrip("/") + "/stream.mjpg"
        while self.viewers > 0:
            try:
                with urllib.request.urlopen(url, timeout=5) as resp:
                    buf = b""
                    while self.viewers > 0:
                        chunk = resp.read1(65536)   # whatever has arrived; read() would wait for 64 KB
                        if not chunk:
                            break
                        buf += chunk
                        while True:
                            start = buf.find(b"\xff\xd8")
                            end = buf.find(b"\xff\xd9", start + 2)
                            if start < 0 or end < 0:
                                if len(buf) > 4_000_000:
                                    buf = b""
                                break
                            jpg, buf = buf[start:end + 2], buf[end + 2:]
                            with self.jpeg_cond:
                                self.jpeg, self.jpeg_seq, self.jpeg_at = jpg, self.jpeg_seq + 1, time.time()
                                self.jpeg_cond.notify_all()
            except OSError:
                time.sleep(1.0)
        self._proxy_thread = None

    def watch(self):
        self.viewers += 1
        if (self._proxy_thread is None or not self._proxy_thread.is_alive()) and self.args.preview:
            self._proxy_thread = threading.Thread(target=self._proxy, daemon=True)
            self._proxy_thread.start()

    def unwatch(self):
        self.viewers -= 1


class FeedRelay:
    """One camera_feeds.py camera: its /info.json, polled every few seconds so the page
    knows whether it is up, and one upstream /stream.mjpg connection while anyone watches.
    Parts are split by their headers, not by JPEG markers, so X-Tags stays with its frame."""

    INFO_EVERY_S = 3.0

    def __init__(self, base_url: str) -> None:
        self.base = base_url.rstrip("/")
        self.info: dict | None = None
        self.info_at = 0.0
        self.part: tuple[bytes, bytes, float] | None = None     # (jpeg, X-Tags, arrival unix s)
        self.seq = 0
        self.cond = threading.Condition()
        self.viewers = 0
        self._thread: threading.Thread | None = None
        threading.Thread(target=self._info_loop, daemon=True).start()

    @property
    def up(self) -> bool:
        return self.info is not None and time.time() - self.info_at < 2.5 * self.INFO_EVERY_S

    def _info_loop(self) -> None:
        while True:
            try:
                with urllib.request.urlopen(self.base + "/info.json", timeout=2) as r:
                    self.info, self.info_at = json.loads(r.read()), time.time()
            except (OSError, ValueError):
                pass
            time.sleep(self.INFO_EVERY_S)

    def _relay(self) -> None:
        while self.viewers > 0:
            try:
                with urllib.request.urlopen(self.base + "/stream.mjpg", timeout=5) as r:
                    while self.viewers > 0:
                        length, tags = None, b"{}"
                        while True:                              # part headers, up to the blank line
                            line = r.readline()
                            if not line:
                                raise ConnectionError("feed ended")
                            line = line.strip()
                            if not line and length is not None:
                                break
                            low = line.lower()
                            if low.startswith(b"content-length:"):
                                length = int(line.split(b":", 1)[1])
                            elif low.startswith(b"x-tags:"):
                                tags = line.split(b":", 1)[1].strip()
                        jpg = r.read(length)
                        with self.cond:
                            self.part, self.seq = (jpg, tags, time.time()), self.seq + 1
                            self.cond.notify_all()
            except (OSError, ValueError):
                time.sleep(1.0)
        self._thread = None

    def watch(self) -> None:
        self.viewers += 1
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._relay, daemon=True)
            self._thread.start()

    def unwatch(self) -> None:
        self.viewers -= 1


def make_handler(hub: Hub):
    page = (HERE / "dashboard.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_a):
            pass

        def _send(self, code, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code, obj):
            self._send(code, json.dumps(obj).encode("utf-8"), "application/json")

        def _may_control(self) -> str | None:
            """None when this request may arm/initialize, else the reason it may not."""
            if not is_local(self.client_address[0]):
                return ("START, INITIALIZE and CALIBRATE only work from a browser on the control "
                        "Orin itself (STOP works from anywhere)")
            if self.headers.get("X-Arena") != "control":
                return "missing X-Arena header (use the dashboard's buttons)"
            origin = self.headers.get("Origin")
            if origin and urlparse(origin).netloc != self.headers.get("Host"):
                return "cross-origin request refused"
            return None

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, page, "text/html; charset=utf-8")
                # a page load looks at the USB at once (the bench), and retries a failed swap
                threading.Thread(target=hub.bench_check, kwargs={"force": True}, daemon=True).start()
            elif self.path.startswith("/api/state"):
                self._json(200, hub.state(client_local=is_local(self.client_address[0])))
            elif self.path.startswith("/video.mjpg"):
                self._stream()
            elif re.match(r"/feed/\d+\.mjpg", self.path):
                i = int(re.match(r"/feed/(\d+)", self.path).group(1))
                if i < len(hub.feeds):
                    self._feed_stream(hub.feeds[i])
                else:
                    self._send(404, b"no such feed", "text/plain")
            elif self.path.startswith("/api/scan.png"):
                png = hub.scan_png()
                if png is None:
                    self._send(404, b"no scan yet", "text/plain")
                else:
                    self._send(200, png.read_bytes(), "image/png")
            else:
                self._send(404, b"not found", "text/plain")

        def _body(self):
            """The request's JSON body, or {}."""
            try:
                n = int(self.headers.get("Content-Length") or 0)
                return json.loads(self.rfile.read(n)) if 0 < n < 65536 else {}
            except (ValueError, OSError):
                return {}

        def do_POST(self):
            if self.path.startswith("/api/stop"):
                self._json(200, hub.disarm())
            elif self.path.startswith(("/api/arm", "/api/init", "/api/scan", "/api/fleet", "/api/flash",
                                       "/api/manual", "/api/bench")):
                why = self._may_control()
                if why:
                    self._json(403, {"error": why})
                elif self.path.startswith("/api/arm"):
                    self._json(*hub.arm())
                elif self.path.startswith("/api/scan"):
                    self._json(*hub.calibrate())
                elif self.path.startswith("/api/fleet"):
                    self._json(*hub.set_fleet(self._body()))
                elif self.path.startswith("/api/flash"):
                    self._json(*hub.flash())
                elif self.path.startswith("/api/manual_off"):
                    self._json(*hub.manual_off())
                elif self.path.startswith("/api/manual"):
                    self._json(*hub.manual(self._body()))
                elif self.path.startswith("/api/bench"):
                    self._json(*hub.bench_use(self._body()))
                else:
                    self._json(*hub.initialize())
            else:
                self._send(404, b"not found", "text/plain")

        def _stream(self):
            if not hub.args.preview:
                self._send(404, b"no preview configured", "text/plain")
                return
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            # A small send buffer: a viewer that cannot keep up blocks the write, and the
            # next frame it gets is the newest one, instead of a backlog played out late.
            try:
                self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 256 * 1024)
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
            hub.watch()
            last = 0
            try:
                while True:
                    with hub.jpeg_cond:
                        if hub.jpeg_seq <= last:
                            hub.jpeg_cond.wait(2.0)
                        if hub.jpeg_seq <= last:
                            continue
                        jpg, last, at = hub.jpeg, hub.jpeg_seq, hub.jpeg_at
                    # X-Frame-Time lets the dashboard measure how far behind its picture is.
                    self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpg)).encode() + b"\r\nX-Frame-Time: "
                                     + str(int(at * 1000)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                pass
            finally:
                hub.unwatch()
                self.close_connection = True

        def _feed_stream(self, feed: FeedRelay):
            """Like _stream, for a --feeds camera; X-Tags rides along with its frame."""
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 256 * 1024)
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
            feed.watch()
            last = 0
            try:
                while True:
                    with feed.cond:
                        if feed.seq <= last:
                            feed.cond.wait(2.0)
                        if feed.seq <= last:
                            continue
                        (jpg, tags, at), last = feed.part, feed.seq
                    self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpg)).encode() + b"\r\nX-Frame-Time: "
                                     + str(int(at * 1000)).encode() + b"\r\nX-Tags: " + tags
                                     + b"\r\n\r\n" + jpg + b"\r\n")
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                pass
            finally:
                feed.unwatch()
                self.close_connection = True

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8080, help="dashboard HTTP port")
    ap.add_argument("--telemetry-port", type=int, default=9871)
    ap.add_argument("--control-port", type=int, default=9872, help="the controller's localhost arm/disarm port")
    ap.add_argument("--preview", default="", help="vision preview base URL, e.g. http://10.42.0.1:8090")
    ap.add_argument("--feeds", default="",
                    help="comma-separated camera_feeds.py base URLs, e.g. http://10.42.0.1:8091,"
                         "http://10.42.0.1:8092 (the cameras the vision service does not use)")
    ap.add_argument("--run-dir", default="~/.arena/runs")
    ap.add_argument("--arena-cli", default=os.environ.get("ARENA_CLI", ""),
                    help="path to the `arena` script; enables the INITIALIZE button (runs `arena up`). "
                         "Default: the ARENA_CLI environment variable, else the `arena` of the checkout "
                         "that has a deploy/arena.local.conf (this one, or the one owning this git "
                         "worktree), else the button is off")
    ap.add_argument("--run-cap-s", type=float, default=float(os.environ.get("ARENA_RUN_CAP_S", "120")),
                    help="a run started from the dashboard disarms itself after this many seconds "
                         "(default 120, or ARENA_RUN_CAP_S)")
    args = ap.parse_args()
    args.arena_cli = args.arena_cli or find_arena_cli()
    hub = Hub(args)
    threading.Thread(target=hub.udp_loop, daemon=True).start()
    httpd = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(hub))
    httpd.daemon_threads = True
    print(f"[hub] dashboard on http://0.0.0.0:{args.port}  telemetry udp :{args.telemetry_port}  "
          f"logging to {hub.run_dir}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        hub.log_fh.close()


if __name__ == "__main__":
    main()
