"""The dashboard's START / INITIALIZE buttons: deploy/hub.py's /api/arm and /api/init.

    cd portable_n1_controller && python -m pytest tests/test_hub_controls.py -q

A real hub (real HTTP server on localhost) is fed synthetic telemetry by a thread, and a fake
controller on a UDP socket plays the control port (arm / disarm), so every refusal and every
automatic stop is checked end to end, not just the readiness arithmetic.
"""

from __future__ import annotations

import importlib.util
import json
import os
import socket
import stat
import sys
import threading
import time
import types
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("arena_hub", ROOT.parent / "deploy" / "hub.py")
hubmod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hubmod)


class FakeController:
    """The controller's localhost control port: records commands, answers like the real one."""

    def __init__(self) -> None:
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.settimeout(0.05)
        self.port = self.sock.getsockname()[1]
        self.cmds: list[str] = []
        self.msgs: list[dict] = []
        self.armed = False
        self.parked: list[int] = []
        self.knows_park = True            # False = a controller from before "park" existed
        self.alive = True
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        while self.alive:
            try:
                raw, addr = self.sock.recvfrom(1024)
            except (socket.timeout, OSError):
                continue
            msg = json.loads(raw)
            cmd = msg["cmd"]
            self.cmds.append(cmd)
            self.msgs.append(msg)
            if cmd in ("arm", "disarm"):
                self.armed = cmd == "arm"
                self.parked = []
            elif cmd == "park" and self.knows_park:
                self.parked = sorted(set(self.parked) | {int(msg["car"])})
            reply = {"armed": self.armed, "state": "RUNNING", "ticks": 1}
            if self.knows_park:
                reply["parked"] = self.parked
            self.sock.sendto(json.dumps(reply).encode(), addr)


def healthy():
    """Telemetry of a ready system: the car inside the arena facing the evader, which is up and to the left."""
    vision = {"src": "vision", "status": "streaming", "mode": "1280x720@30", "fps": 30.0,
              "arena": [0.915, 0.915],
              "vehicles": [{"id": 1, "role": "P1", "seen": True, "vis": 100.0, "x": 0.1, "y": -0.2, "h": 1.5708},
                           {"id": 0, "role": "EVADER", "seen": True, "vis": 100.0, "x": -0.4, "y": 0.5, "h": 0.0}]}
    control = {"src": "control", "state": "RUNNING", "armed": False, "n": 1, "model": "m",
               "cars": [{"idx": 0, "addr": "serial:x", "rtt_ms": 16.0, "ack_age_s": 0.05, "slot": True}],
               "lat_ms": {"total": {"p50": 50.0, "p95": 60.0}},
               "poses": {"pursuers": [[0.1, -0.2, 1.5708]], "evader": [-0.4, 0.5, 0.0]},
               "cmd": [1.0, 1.0], "hold_radius": 0.6, "hold": [False], "stall_reason": ""}
    return vision, control


class Rig:
    def __init__(self, tmp_path, *, cap_s=120.0, arena_cli="", ctl=True, feeds="") -> None:
        self.fc = FakeController()
        args = types.SimpleNamespace(telemetry_port=0, control_port=self.fc.port, preview="",
                                     run_dir=str(tmp_path / "runs"), arena_cli=arena_cli, run_cap_s=cap_s,
                                     feeds=feeds)
        self.hub = hubmod.Hub(args)
        self.vision, self.control = healthy()
        self.alive = True
        threading.Thread(target=self._feed, daemon=True).start()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), hubmod.make_handler(self.hub))
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        time.sleep(0.25)

    def _feed(self) -> None:
        while self.alive:
            self.control["armed"] = self.fc.armed
            self.hub.ingest(dict(self.vision))
            self.hub.ingest(dict(self.control))
            time.sleep(0.1)

    def post(self, path, headers=None, data=None):
        h = dict({"X-Arena": "control"} if headers is None else headers)
        body = b""
        if data is not None:
            body, h["Content-Type"] = json.dumps(data).encode(), "application/json"
        req = urllib.request.Request(self.base + path, method="POST", headers=h, data=body)
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def state(self):
        with urllib.request.urlopen(self.base + "/api/state", timeout=5) as r:
            return json.loads(r.read())

    def failing(self):
        return [c["name"] for c in self.hub.readiness()["checks"] if not c["ok"]]

    def close(self) -> None:
        self.alive = False
        self.fc.alive = False
        self.hub._watch_gen += 1
        self.httpd.shutdown()
        self.hub.log_fh.close()


@pytest.fixture
def rig(tmp_path):
    made = []

    def make(**kw):
        r = Rig(tmp_path, **kw)
        made.append(r)
        return r
    yield make
    for r in made:
        r.close()


def test_a_healthy_system_is_ready(rig):
    r = rig()
    assert r.hub.readiness()["ok"], r.failing()
    s = r.state()
    assert s["ready"]["ok"] and s["can_control"] is True and s["ready"]["hold_radius"] == 0.6


@pytest.mark.parametrize("what, expect", [
    (lambda r: r.vision["vehicles"][0].update(seen=False), "car and evader both seen"),
    (lambda r: r.control["cars"][0].update(ack_age_s=3.0), "every car link is answering"),
    (lambda r: r.control.update(state="STALLED", stall_reason="no pose frames"), "controller is RUNNING and disarmed"),
    (lambda r: r.control["lat_ms"]["total"].update(p95=180.0), "camera to command latency within budget"),
    (lambda r: r.control["poses"].update(pursuers=[[0.88, 0.0, 1.5708]]), "car starts inside the arena"),
    (lambda r: r.control.update(cmd=[1.0, -1.0]), "steering sign agrees with the evader's side (frame not mirrored)"),
    (lambda r: r.vision.update(drift_px=40.0), "no error alerts"),
])
def test_each_failure_is_named_and_blocks_start(rig, what, expect):
    r = rig()
    what(r)
    time.sleep(0.35)
    assert expect in r.failing()
    code, body = r.post("/api/arm")
    assert code == 409 and expect in body["error"]
    assert "arm" not in r.fc.cmds, "the controller must never see an arm the hub refused"


def test_start_arms_the_controller_and_reports_the_run(rig):
    r = rig()
    code, body = r.post("/api/arm")
    assert code == 200 and body["armed"] is True and r.fc.cmds == ["arm"]
    time.sleep(0.3)
    run = r.state()["run"]
    assert run["armed_at"] is not None and run["remaining_s"] is not None and run["halt_reason"] is None
    assert not r.hub.readiness()["ok"], "an armed system must not offer a second START"


def test_a_stranger_on_the_network_can_stop_but_not_start_or_initialize(rig, monkeypatch):
    r = rig()
    monkeypatch.setattr(hubmod, "is_local", lambda addr: False)
    assert r.post("/api/arm")[0] == 403 and r.post("/api/init")[0] == 403
    assert r.fc.cmds == []
    assert r.post("/api/stop", headers={})[0] == 200 and r.fc.cmds == ["disarm"], "STOP must stay open to everyone"
    assert r.state()["can_control"] is False


def test_start_needs_the_dashboards_header_and_a_same_origin_request(rig):
    r = rig()
    assert r.post("/api/arm", headers={})[0] == 403
    assert r.post("/api/arm", headers={"X-Arena": "control", "Origin": "http://evil.example"})[0] == 403
    assert r.fc.cmds == []
    assert r.post("/api/arm", headers={"X-Arena": "control", "Origin": r.base})[0] == 200


def test_watchdog_disarms_at_the_time_cap(rig):
    r = rig(cap_s=0.6)
    assert r.post("/api/arm")[0] == 200
    time.sleep(1.6)
    assert r.fc.cmds[0] == "arm" and r.fc.cmds.count("disarm") >= 1
    assert "time cap" in r.state()["run"]["halt_reason"]


def test_watchdog_disarms_when_the_car_leaves_the_arena(rig):
    r = rig()
    assert r.post("/api/arm")[0] == 200
    time.sleep(0.4)
    r.control["poses"]["pursuers"] = [[-1.05, 0.1, 3.1]]
    time.sleep(0.6)
    assert "disarm" in r.fc.cmds
    assert "left the arena" in r.state()["run"]["halt_reason"]


def test_with_three_cars_one_leaving_the_arena_is_parked_and_the_others_play_on(rig):
    r = rig()
    three_cars(r)
    time.sleep(0.3)
    assert r.post("/api/arm")[0] == 200
    time.sleep(0.4)
    r.control["poses"]["pursuers"][2] = [0.2, 1.30, 1.57]          # car 2 crossed the top tape
    time.sleep(0.6)
    assert {"cmd": "park", "car": 2} in r.fc.msgs and "disarm" not in r.fc.cmds, \
        "one car out must stop that car, not end everyone's run"
    assert r.state()["run"]["parked"] == [2]
    assert any("P3 left the arena" in e for _t, e in r.state()["events"])
    r.control["poses"]["pursuers"][0] = [-1.30, 0.0, 3.1]
    r.control["poses"]["pursuers"][1] = [0.0, -1.30, -1.57]
    time.sleep(0.6)
    assert "disarm" in r.fc.cmds and r.state()["run"]["halt_reason"] == "every car left the arena"


def test_a_controller_that_does_not_confirm_the_park_ends_the_run(rig):
    r = rig()
    r.fc.knows_park = False
    three_cars(r)
    time.sleep(0.3)
    assert r.post("/api/arm")[0] == 200
    time.sleep(0.4)
    r.control["poses"]["pursuers"][2] = [0.2, 1.30, 1.57]
    time.sleep(0.6)
    assert "disarm" in r.fc.cmds and "could not be parked" in r.state()["run"]["halt_reason"]


def test_watchdog_ends_the_run_when_the_pose_feed_is_lost_rather_than_resuming(rig):
    r = rig()
    assert r.post("/api/arm")[0] == 200
    time.sleep(0.4)
    r.control.update(state="STALLED", stall_reason="no pose frames")
    time.sleep(1.8)
    assert "disarm" in r.fc.cmds and "pose feed lost" in r.state()["run"]["halt_reason"]


def test_an_operator_stop_ends_the_run_quietly(rig):
    r = rig()
    assert r.post("/api/arm")[0] == 200
    time.sleep(0.4)
    assert r.post("/api/stop", headers={})[0] == 200
    time.sleep(2.0)
    assert "STOP" in r.state()["run"]["halt_reason"]


def script(tmp_path, body, name="arena"):
    p = tmp_path / name
    p.write_text("#!/bin/sh\n" + body)
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return str(p)


def test_initialize_runs_arena_up_and_reports_its_output(rig, tmp_path):
    cli = script(tmp_path, 'echo "$1 started"; echo "  \x1b[32mok\x1b[0m   camera"; exit 0\n')
    r = rig(arena_cli=cli)
    assert r.state()["can_init"] is True
    assert r.post("/api/init") == (200, {"started": True})
    for _ in range(40):
        job = r.state()["init"]
        if not job["running"]:
            break
        time.sleep(0.1)
    assert job["ok"] is True and job["rc"] == 0
    assert job["lines"] == ["up started", "  ok   camera"], "output is kept, ANSI colours stripped"


def test_initialize_that_fails_says_so(rig, tmp_path):
    r = rig(arena_cli=script(tmp_path, 'echo "FAIL pipeline not healthy"; exit 1\n'))
    assert r.post("/api/init")[0] == 200
    time.sleep(0.8)
    job = r.state()["init"]
    assert job["ok"] is False and job["rc"] == 1 and "FAIL" in job["lines"][-1]


def test_initialize_refuses_while_armed_or_already_running_or_unconfigured(rig, tmp_path):
    r = rig(arena_cli=script(tmp_path, "sleep 1.5\n"))
    assert r.post("/api/init")[0] == 200
    assert r.post("/api/init")[0] == 409, "one arena up at a time"
    time.sleep(1.9)
    assert r.post("/api/arm")[0] == 200
    time.sleep(0.4)
    code, body = r.post("/api/init")
    assert code == 409 and "ARMED" in body["error"], "never restart services under a driving car"
    assert rig().post("/api/init")[0] == 501, "no --arena-cli: the button must say so, not guess"


def wait_job(r, limit=6.0):
    t0 = time.time()
    while time.time() - t0 < limit:
        job = r.state()["init"]
        if not job["running"]:
            return job
        time.sleep(0.1)
    raise AssertionError("job never finished")


def test_calibrate_scans_then_brings_the_camera_service_back(rig, tmp_path):
    r = rig(arena_cli=script(tmp_path, 'echo "arena $1"; exit 0\n'))
    assert r.post("/api/scan") == (200, {"started": True})
    job = wait_job(r)
    assert job["kind"] == "scan" and job["ok"] is True
    assert job["lines"] == ["arena scan", "--- arena up --no-cars ---", "arena up"], \
        "CALIBRATE = scan (with exposure tuning), then up without the cars (no car WiFi)"


def test_a_failed_calibration_says_so_but_brings_the_camera_back_to_fix_tags_by(rig, tmp_path):
    r = rig(arena_cli=script(tmp_path, '[ "$1" = scan ] && { echo "SCAN FAILED: tag 11 not seen"; exit 1; }\n'
                                       'echo "arena $1"\n'))
    assert r.post("/api/scan")[0] == 200
    job = wait_job(r)
    assert job["ok"] is False and job["rc"] == 1, "the scan's failure is the job's result"
    assert job["lines"] == ["SCAN FAILED: tag 11 not seen", "--- arena up --no-cars ---", "arena up"]


def test_the_scans_verdict_stays_visible_after_arena_up_scrolls_the_log(rig, tmp_path):
    body = ('[ "$1" = scan ] && { echo "  [ ok ] tag 10 (corner): seen 100%"; '
            'echo "  [WARN] tag 11 (corner): seen 47% of frames, 19.2 px"; '
            'echo "  [FAIL] calibration: need 4 corner tags"; exit 1; }\n'
            'i=0; while [ $i -lt 100 ]; do echo "up line $i"; i=$((i+1)); done\n')
    r = rig(arena_cli=script(tmp_path, body))
    assert r.post("/api/scan")[0] == 200
    job = wait_job(r)
    assert not any("[FAIL]" in l for l in job["lines"]), "the log tail is all `arena up` by now"
    assert job["summary"] == ["arena scan --tune-exposure: FAILED (exit 1)",
                              "  [WARN] tag 11 (corner): seen 47% of frames, 19.2 px",
                              "  [FAIL] calibration: need 4 corner tags",
                              "arena up --no-cars: ok"]


def test_initialize_does_not_retry_after_its_own_failure(rig, tmp_path):
    r = rig(arena_cli=script(tmp_path, 'echo "arena $1"; exit 3\n'))
    assert r.post("/api/init")[0] == 200
    job = wait_job(r)
    assert job["rc"] == 3 and job["lines"] == ["arena up"]


def test_calibrate_shares_one_slot_with_initialize_and_refuses_while_armed(rig, tmp_path):
    r = rig(arena_cli=script(tmp_path, "sleep 1.2\n"))
    assert r.post("/api/init")[0] == 200
    code, body = r.post("/api/scan")
    assert code == 409 and "INITIALIZE is already running" in body["error"], "both take the camera"
    wait_job(r)
    assert r.post("/api/arm")[0] == 200
    time.sleep(0.4)
    code, body = r.post("/api/scan")
    assert code == 409 and "ARMED" in body["error"]
    assert rig().post("/api/scan")[0] == 501, "no --arena-cli: the button must say so, not guess"


def test_only_the_control_orin_may_calibrate(rig, tmp_path, monkeypatch):
    r = rig(arena_cli=script(tmp_path, "exit 0\n"))
    assert r.post("/api/scan", headers={})[0] == 403, "needs the dashboard's header"
    monkeypatch.setattr(hubmod, "is_local", lambda addr: False)
    assert r.post("/api/scan")[0] == 403
    assert r.state()["init"]["started"] is None


def test_the_latest_scan_snapshot_is_served(rig, tmp_path):
    r = rig()
    old, new = tmp_path / "old.png", tmp_path / "new.png"
    r.hub.scan_pngs = [old, new]
    assert r.state()["scan_png"] is None
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(r.base + "/api/scan.png", timeout=5)
    assert e.value.code == 404
    old.write_bytes(b"\x89PNG old")
    new.write_bytes(b"\x89PNG new")
    t = time.time()
    os.utime(old, (t - 60, t - 60))
    with urllib.request.urlopen(r.base + "/api/scan.png", timeout=5) as resp:
        assert resp.read() == b"\x89PNG new" and resp.headers["Content-Type"] == "image/png"
    assert r.state()["scan_png"] == pytest.approx(new.stat().st_mtime)


FLEET_CLI = (
    'if [ "$1 $2" = "fleet --json" ]; then echo \'{"model":"models/n1_catch","pursuers":1,"tags":[1,2,3],'
    '"models":[{"name":"models/n1_catch","pursuers":1},{"name":"models/c37","pursuers":3}]}\'; exit 0; fi\n'
    'echo "arena $*"; exit 0\n')


def test_the_fleet_menu_reads_the_arena_cli_and_apply_saves_then_restarts(rig, tmp_path):
    r = rig(arena_cli=script(tmp_path, FLEET_CLI))
    for _ in range(50):
        fleet = r.state()["fleet"]
        if fleet.get("model"):
            break
        time.sleep(0.1)
    assert fleet["pursuers"] == 1 and [m["name"] for m in fleet["models"]] == ["models/n1_catch", "models/c37"]
    assert r.post("/api/fleet", data={"pursuers": "3", "model": "models/c37"}) == (200, {"started": True})
    for _ in range(50):
        job = r.state()["init"]
        if not job["running"]:
            break
        time.sleep(0.1)
    assert job["kind"] == "fleet" and job["ok"] is True
    assert "arena fleet --pursuers 3 --model models/c37" in job["lines"], "the CLI validates and saves it"
    assert "arena up --restart" in job["lines"], "then the controller and camera service restart with it"


def test_apply_refuses_bad_input_and_strangers(rig, tmp_path, monkeypatch):
    r = rig(arena_cli=script(tmp_path, FLEET_CLI))
    assert r.post("/api/fleet", data={"pursuers": "3", "model": "../../etc/passwd"})[0] == 400
    assert r.post("/api/fleet", data={"pursuers": "0", "model": "models/x"})[0] == 400
    assert r.post("/api/fleet", data={"pursuers": "3", "model": "models/x"}, headers={})[0] == 403
    monkeypatch.setattr(hubmod, "is_local", lambda addr: False)
    assert r.post("/api/fleet", data={"pursuers": "3", "model": "models/x"})[0] == 403
    assert r.state()["init"]["started"] is None, "nothing ran"


class FakeFeed:
    """tools/camera_feeds.py serve for one camera: /info.json, and a stream whose parts carry X-Tags."""

    INFO = {"index": 1, "name": "Webcam(X1)", "mode": "1280x720@30", "floor_px": 21.0, "roles": {"10": "corner"}}

    def __init__(self) -> None:
        frames = [(b"\xff\xd8frame%d\xff\xd9" % i, b'{"ms":4.2,"d":[[10,24.0,1,2,3,4,5,6,7,%d]]}' % i)
                  for i in range(3)]

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_a):
                pass

            def do_GET(self):
                if self.path.startswith("/info"):
                    body = json.dumps(FakeFeed.INFO).encode()
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=arenaframe")
                self.end_headers()
                try:
                    while True:
                        for jpg, tags in frames:
                            self.wfile.write(b"--arenaframe\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n"
                                             b"X-Frame-Time: 1\r\nX-Tags: %s\r\n\r\n%s\r\n" % (len(jpg), tags, jpg))
                            time.sleep(0.05)
                except OSError:
                    pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"


def closed_port_url() -> str:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return f"http://127.0.0.1:{port}"


def read_part(resp) -> tuple[dict, bytes]:
    """One multipart part from the hub: its headers and body."""
    headers = {}
    while True:
        line = resp.readline().strip()
        if not line:
            if headers:
                break
            continue
        if b":" in line:
            k, v = line.split(b":", 1)
            headers[k.decode().lower()] = v.strip().decode()
    return headers, resp.read(int(headers["content-length"]))


def test_without_feeds_the_state_lists_none_and_a_feed_url_is_404(rig):
    r = rig()
    assert r.state()["feeds"] == []
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(r.base + "/feed/0.mjpg", timeout=5)
    assert e.value.code == 404


def test_the_state_says_which_corner_camera_feeds_are_up(rig):
    feed = FakeFeed()
    r = rig(feeds=f"{feed.url},{closed_port_url()}")
    deadline = time.time() + 3
    while time.time() < deadline and not r.state()["feeds"][0]["up"]:
        time.sleep(0.05)
    feeds = r.state()["feeds"]
    assert feeds[0] == {"i": 0, "up": True, "info": FakeFeed.INFO}
    assert feeds[1] == {"i": 1, "up": False, "info": None}


def test_a_feed_is_relayed_with_each_frames_own_tags(rig):
    feed = FakeFeed()
    r = rig(feeds=feed.url)
    with urllib.request.urlopen(r.base + "/feed/0.mjpg", timeout=5) as resp:
        assert resp.headers["Content-Type"].startswith("multipart/x-mixed-replace")
        for _ in range(4):
            headers, body = read_part(resp)
            n = int(body[len(b"\xff\xd8frame"):-2])
            tags = json.loads(headers["x-tags"])
            # the tags that came with frame n are frame n's, not a later frame's
            assert tags["d"][0][0] == 10 and tags["d"][0][-1] == n and tags["ms"] == 4.2
            assert abs(int(headers["x-frame-time"]) / 1000.0 - time.time()) < 5
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(r.base + "/feed/1.mjpg", timeout=5)
    assert e.value.code == 404


# ------------------------------------------------------------- FLASH CAR (2026-11-13) ----
def test_flash_car_flashes_the_usb_board_then_brings_the_services_back(rig, tmp_path, monkeypatch):
    monkeypatch.setattr(hubmod, "usb_esp_ports", lambda: ["/dev/serial/by-id/usb-Silicon_Labs_CP2102N_x-if00-port0"])
    r = rig(arena_cli=script(tmp_path, 'echo "arena $*"; exit 0\n'))
    assert r.state()["usb_esp"] == ["usb-Silicon_Labs_CP2102N_x-if00-port0"], "the page shows which board"
    assert r.post("/api/flash") == (200, {"started": True})
    job = wait_job(r)
    assert job["kind"] == "flash" and job["ok"] is True
    assert job["lines"] == ["arena flash --usb", "--- arena up ---", "arena up"]


def test_flash_car_needs_a_board_on_usb(rig, tmp_path, monkeypatch):
    monkeypatch.setattr(hubmod, "usb_esp_ports", lambda: [])
    r = rig(arena_cli=script(tmp_path, 'echo "arena $*"; exit 0\n'))
    code, body = r.post("/api/flash")
    assert code == 409 and "USB" in body["error"]
    assert r.state()["init"]["started"] is None, "nothing ran"


def test_flash_car_is_refused_while_armed_and_to_strangers(rig, tmp_path, monkeypatch):
    monkeypatch.setattr(hubmod, "usb_esp_ports", lambda: ["/dev/serial/by-id/usb-Espressif_x"])
    r = rig(arena_cli=script(tmp_path, 'echo "arena $*"; exit 0\n'))
    assert r.post("/api/arm")[0] == 200
    time.sleep(0.3)
    assert r.post("/api/flash")[0] == 409, "the car reboots: never while it drives"
    r.post("/api/stop")
    monkeypatch.setattr(hubmod, "is_local", lambda addr: False)
    assert r.post("/api/flash")[0] == 403


def test_a_python_steps_output_shows_while_it_runs_not_only_at_the_end(rig, tmp_path):
    # arena.py, PlatformIO and esptool are Python: piped, they buffered everything and every
    # long job (CALIBRATE, FLASH CAR) looked frozen on the page until it ended (2026-11-13).
    cli = tmp_path / "arena"
    cli.write_text("#!/usr/bin/env python3\nimport time\nprint('step one done')\ntime.sleep(2.0)\nprint('end')\n")
    cli.chmod(0o755)
    r = rig(arena_cli=str(cli))
    assert r.post("/api/init")[0] == 200
    time.sleep(1.0)
    job = r.state()["init"]
    assert job["running"] and "step one done" in job["lines"], job["lines"]
    assert job["step"] == "arena up" and job["step_started"]
    assert wait_job(r)["lines"][-1] == "end"


def test_a_silent_step_still_gets_killed_at_its_time_limit(rig, tmp_path, monkeypatch):
    monkeypatch.setitem(hubmod.Hub.JOBS, "init", ("INITIALIZE", [("up", 1, False)]))
    r = rig(arena_cli=script(tmp_path, "sleep 30\n"))
    assert r.post("/api/init")[0] == 200
    job = wait_job(r, limit=8.0)
    assert job["ok"] is False and "took longer than 1 s" in job["lines"][-1]



# ---------------------------------------------------------- MANUAL DRIVE (2026-11-13) ----
def test_manual_drive_is_passed_to_the_controller_clamped(rig):
    r = rig()
    assert r.post("/api/manual", data={"thr": 0.6, "steer": -2, "car": 0})[0] == 200
    assert r.fc.msgs[-1] == {"cmd": "manual", "thr": 0.6, "steer": -1.0, "car": 0}
    assert r.post("/api/manual", data={"thr": "fast"})[0] == 200
    assert r.fc.msgs[-1]["thr"] == 0.0, "garbage is zero, never a guess"
    assert r.post("/api/manual_off")[0] == 200 and r.fc.cmds[-1] == "manual_off"


def test_manual_drive_needs_the_control_orin_and_the_header(rig, monkeypatch):
    r = rig()
    assert r.post("/api/manual", headers={}, data={"thr": 1})[0] == 403
    monkeypatch.setattr(hubmod, "is_local", lambda addr: False)
    assert r.post("/api/manual", data={"thr": 1})[0] == 403
    assert "manual" not in r.fc.cmds


def test_a_controller_refusal_comes_back_as_409(rig, monkeypatch):
    r = rig()
    monkeypatch.setattr(r.hub, "_ctl", lambda cmd, **f: {"armed": True, "manual": False,
                                                         "error": "the policy is driving (ARMED): press STOP first"})
    code, body = r.post("/api/manual", data={"thr": 1})
    assert code == 409 and "ARMED" in body["error"]



def test_a_three_car_model_gets_a_150_ms_latency_budget_and_one_car_keeps_100(rig):
    r = rig()
    r.control["lat_ms"]["total"].update(p95=130.0)
    time.sleep(0.3)
    assert "camera to command latency within budget" in r.failing()
    assert r.hub.readiness()["budget_ms"] == 100.0
    r.control["n"] = 3
    time.sleep(0.3)
    assert "camera to command latency within budget" not in r.failing()
    assert r.hub.readiness()["budget_ms"] == 150.0 and not any("budget" in a["text"] for a in r.hub.alerts())
    r.control["lat_ms"]["total"].update(p95=160.0)
    time.sleep(0.3)
    assert "camera to command latency within budget" in r.failing()
    assert any("over the 150 ms budget" in a["text"] for a in r.hub.alerts())


def three_cars(r):
    """Make the rig's controller a 3-car model with every car linked and inside the arena."""
    r.control.update(n=3, cmd=[1.0, 0.0, 1.0, 0.0, 1.0, 0.0], hold=[False] * 3,
                     cars=[{"idx": i, "addr": f"ble:hive-car{i}", "rtt_ms": 16.0, "ack_age_s": 0.05, "slot": True}
                           for i in range(3)])
    r.control["poses"].update(pursuers=[[0.1, -0.2, 1.5708], [-0.3, -0.3, 1.5708], [0.4, -0.4, 1.5708]])
    # the camera service of a 3-car fleet tracks P1..P3 (+ the evader)
    r.vision["vehicles"] = [r.vision["vehicles"][0]] + [
        {"id": k, "role": f"P{k}", "seen": True, "vis": 100.0, "x": x, "y": y, "h": 1.5708}
        for k, (x, y) in ((2, (-0.3, -0.3)), (3, (0.4, -0.4)))] + [r.vision["vehicles"][-1]]


def test_three_linked_cars_inside_the_arena_are_ready(rig):
    r = rig()
    three_cars(r)
    time.sleep(0.3)
    assert r.hub.readiness()["ok"], r.failing()


def test_a_three_car_model_with_one_car_address_blocks_start(rig):
    r = rig()
    three_cars(r)
    r.control["cars"] = r.control["cars"][:1]
    time.sleep(0.3)
    chk = next(c for c in r.hub.readiness()["checks"] if c["name"] == "every car link is answering")
    assert chk["ok"] is False and "drives 3 cars but only 1 linked" in chk["detail"]
    assert any("only 1 car address" in a["text"] for a in r.hub.alerts())
    code, body = r.post("/api/arm")
    assert code == 409 and "arm" not in r.fc.cmds


def test_any_of_three_cars_outside_the_arena_blocks_start(rig):
    r = rig()
    three_cars(r)
    r.control["poses"]["pursuers"][2] = [0.88, 0.0, 1.5708]
    time.sleep(0.3)
    chk = next(c for c in r.hub.readiness()["checks"] if c["name"] == "car starts inside the arena")
    assert chk["ok"] is False and "P3" in chk["detail"]


def test_a_three_car_play_steering_away_from_the_evader_is_shown_but_does_not_block(rig):
    r = rig()
    three_cars(r)
    r.control["cmd"] = [1.0, -1.0, 1.0, 0.0, 1.0, 0.0]       # evader up-left, car 0 steers right
    time.sleep(0.3)
    rd = r.hub.readiness()
    chk = next(c for c in rd["checks"] if c["name"].startswith("steering sign"))
    assert chk["ok"] is False and chk["advisory"] is True and "not blocking" in chk["detail"]
    assert rd["ok"] is True


def test_arena_up_drives_the_first_n_cars_of_the_fleet_list(capsys, monkeypatch):
    spec = importlib.util.spec_from_file_location("arena_cli", ROOT.parent / "deploy" / "arena.py")
    cli = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "arena_cli", cli)     # its dataclasses look themselves up there
    spec.loader.exec_module(cli)
    three = "ble:hive-car0, ble:hive-car1,ble:hive-car2"
    assert cli.fleet_esp(three, 1) == "ble:hive-car0"
    assert cli.fleet_esp(three, 3) == "ble:hive-car0,ble:hive-car1,ble:hive-car2"
    assert cli.fleet_esp("auto", 3) == "auto"
    assert "warn" not in capsys.readouterr().out
    assert cli.fleet_esp("ble:hive-car0", 3) == "ble:hive-car0"
    assert "[1, 2] have no address" in capsys.readouterr().out


def _arena_cli(monkeypatch):
    spec = importlib.util.spec_from_file_location("arena_cli", ROOT.parent / "deploy" / "arena.py")
    cli = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "arena_cli", cli)
    spec.loader.exec_module(cli)
    return cli


def test_the_cars_on_the_hotspot_are_found_by_index_and_a_late_car_keeps_its_last_address(
        monkeypatch, tmp_path, capsys):
    cli = _arena_cli(monkeypatch)
    cache, t = tmp_path / "cars.json", [0.0]

    def clock():
        t[0] += 1.0
        return t[0]
    answers = [{2: {"ip": "10.43.0.12", "car": 2}}, {0: {"ip": "10.43.0.10", "car": 0}, 1: {"ip": "10.43.0.11", "car": 1}}]
    disc = lambda timeout_s: answers.pop(0) if answers else {}       # noqa: E731
    assert cli.hotspot_cars(3, 10.0, disc, cache, clock) == "10.43.0.10:8888,10.43.0.11:8888,10.43.0.12:8888"
    # next session car 1 is still booting: it keeps its address and START waits for its ACKs
    disc = lambda timeout_s: {0: {"ip": "10.43.0.10", "car": 0}, 2: {"ip": "10.43.0.12", "car": 2}}  # noqa: E731
    assert cli.hotspot_cars(3, 3.0, disc, cache, clock) == "10.43.0.10:8888,10.43.0.11:8888,10.43.0.12:8888"
    assert "car 1 not answering yet" in capsys.readouterr().out


def test_a_car_never_seen_on_the_hotspot_or_two_on_one_index_get_a_silent_slot_not_a_dead_start(
        monkeypatch, tmp_path, capsys):
    cli = _arena_cli(monkeypatch)
    t = [0.0]

    def clock():
        t[0] += 1.0
        return t[0]
    # cars 1 and 2 are off: car 0 still links, the others wait in slots nothing answers on
    esp = cli.hotspot_cars(3, 3.0, lambda timeout_s: {0: {"ip": "10.43.0.10", "car": 0}}, tmp_path / "c.json", clock)
    assert esp == "10.43.0.10:8888,127.0.0.1:8901,127.0.0.1:8902"
    assert "car 1 has not joined the hotspot" in capsys.readouterr().out
    sys.path.insert(0, str(ROOT))
    from pc_controller.esp_link import parse_targets
    assert len(parse_targets(esp)) == 3                    # the controller accepts it (no duplicates)
    # two cars on index 1: neither drives (the wrong one would obey), the rest link
    dup = {0: {"ip": "10.43.0.10", "car": 0}, 1: {"ip": "10.43.0.11", "car": 1}, 2: {"ip": "10.43.0.12", "car": 2},
           -1: [{"ip": "10.43.0.11", "car": 1}, {"ip": "10.43.0.13", "car": 1}]}
    esp = cli.hotspot_cars(3, 3.0, lambda timeout_s: dict(dup), tmp_path / "c.json", clock)
    assert esp == "10.43.0.10:8888,127.0.0.1:8901,10.43.0.12:8888"
    assert "two cars answer to this CAR_INDEX (10.43.0.11, 10.43.0.13)" in capsys.readouterr().out
    # nothing at all (all cars off, or the hotspot just came up): still an address per slot
    assert cli.hotspot_cars(3, 3.0, lambda timeout_s: {}, tmp_path / "none.json", clock) == \
        "127.0.0.1:8900,127.0.0.1:8901,127.0.0.1:8902"


def test_the_bench_drives_the_car_on_usb_in_the_slot_of_its_own_index(monkeypatch, tmp_path):
    cli = _arena_cli(monkeypatch)
    cache = tmp_path / "cars.json"
    cache.write_text('{"0": "10.43.0.169", "2": "10.43.0.135"}')
    monkeypatch.setattr(cli, "HOTSPOT_CARS", cache)
    monkeypatch.setattr(cli, "usb_esp_ports", lambda: ["/dev/serial/by-id/board-b"])
    probe = types.SimpleNamespace(stdout='{"car":1,"fw":"x"}\n', returncode=0)
    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **k: probe)
    cfg = types.SimpleNamespace(control=types.SimpleNamespace(local=True, python="python3"))
    assert cli.usb_bench_esp(cfg, 3, {}) == \
        "10.43.0.169:8888,serial:/dev/serial/by-id/board-b,10.43.0.135:8888"
    cache.unlink()                                         # no hotspot history: still one address per slot
    esp = cli.usb_bench_esp(cfg, 3, {})
    assert esp == "127.0.0.1:8900,serial:/dev/serial/by-id/board-b,127.0.0.1:8902"
    sys.path.insert(0, str(ROOT))
    from pc_controller.esp_link import parse_targets
    assert len(parse_targets(esp)) == 3                    # the controller accepts it (no duplicates)
    nothing = "127.0.0.1:8900,127.0.0.1:8901,127.0.0.1:8902"
    monkeypatch.setattr(cli, "usb_esp_ports", lambda: [])
    assert cli.usb_bench_esp(cfg, 3, {}) == nothing       # no board yet: nothing drives, nothing stops
    monkeypatch.setattr(cli, "usb_esp_ports", lambda: ["/dev/serial/by-id/board-b"])
    probe.stdout = '{"car":4}\n'
    assert cli.usb_bench_esp(cfg, 3, {}) == nothing       # an index the model has no slot for
    probe.stdout = ""
    assert cli.usb_bench_esp(cfg, 3, {}) == nothing       # a board that does not answer


def _wait_job(r):
    for _ in range(50):
        job = r.state()["init"]
        if not job["running"]:
            return job
        time.sleep(0.1)
    return job


def test_the_bench_switches_to_a_single_board_by_itself_and_lets_the_operator_pick_among_several(
        rig, tmp_path, monkeypatch):
    log = tmp_path / "calls"
    cli = script(tmp_path, f'echo "$@" >> {log}; echo "$1 ok"; exit 0\n')
    r = rig(arena_cli=cli)
    r.hub.fleet = {"esp": "usb", "tags": [1, 2, 3]}
    boards = ["/dev/serial/by-id/usb-Silicon_Labs_CP2102N_aaaa1111-if00-port0"]
    monkeypatch.setattr(hubmod, "usb_esp_ports", lambda: list(boards))
    monkeypatch.setattr(hubmod, "probe_board", lambda path: 0 if "aaaa" in path else 2)
    r.control["cars"] = [{"idx": i, "addr": f"127.0.0.1:{8900 + i}", "ack_age_s": None} for i in range(3)]
    time.sleep(0.3)
    # one board, not the controller's: INITIALIZE by itself, once
    assert r.hub.bench_check() is True
    _wait_job(r)
    assert r.hub.bench_check() is False, "the same board must not restart the controller again"
    ups = lambda: [ln for ln in log.read_text().splitlines() if ln.startswith("up")]   # noqa: E731
    assert ups() == ["up"]
    # the controller now drives it over its cable: nothing to do
    r.control["cars"][0] = {"idx": 0, "addr": "serial:" + boards[0], "ack_age_s": 0.05}
    time.sleep(0.3)
    assert r.hub.bench_check(force=True) is False
    # a second board: never both, never a guess; the page lists both, which car each is
    boards.append("/dev/serial/by-id/usb-Silicon_Labs_CP2102N_bbbb2222-if00-port0")
    assert r.hub.bench_check() is False
    st = r.state()["bench"]
    assert st["on"] is True and [(b["car"], b["in_use"]) for b in st["boards"]] == [(0, True), (2, False)]
    code, body = r.post("/api/bench", data={"port": Path(boards[1]).name})
    assert code == 200, body
    _wait_job(r)
    assert ups()[-1] == f"up --usb-board {boards[1]}"
    assert r.post("/api/bench", data={"port": "nope"})[0] == 400
    assert r.post("/api/bench", headers={}, data={"port": Path(boards[1]).name})[0] == 403
    r.hub.fleet = {"esp": "auto"}
    assert r.post("/api/bench", data={"port": Path(boards[1]).name})[0] == 409, "only in bench mode"


def test_arena_up_drives_only_the_chosen_board_when_several_are_on_usb(monkeypatch, tmp_path):
    cli = _arena_cli(monkeypatch)
    monkeypatch.setattr(cli, "HOTSPOT_CARS", tmp_path / "none.json")
    two = ["/dev/serial/by-id/board-a", "/dev/serial/by-id/board-b"]
    monkeypatch.setattr(cli, "usb_esp_ports", lambda: list(two))
    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **k: types.SimpleNamespace(stdout='{"car":2}\n'))
    cfg = types.SimpleNamespace(control=types.SimpleNamespace(local=True, python="python3"))
    assert cli.usb_bench_esp(cfg, 3, {}) == \
        "127.0.0.1:8900,127.0.0.1:8901,127.0.0.1:8902"    # two boards and no choice: drive neither
    assert cli.usb_bench_esp(cfg, 3, {}, "board-b") == \
        "127.0.0.1:8900,127.0.0.1:8901,serial:/dev/serial/by-id/board-b"
    with pytest.raises(SystemExit):
        cli.usb_bench_esp(cfg, 3, {}, "board-c")


def test_facing_outward_near_the_edge_is_shown_but_does_not_block_start(rig):
    r = rig()
    r.control["poses"].update(pursuers=[[0.75, 0.0, 0.0]])
    time.sleep(0.3)
    rd = r.hub.readiness()
    chk = next(c for c in rd["checks"] if c["name"].startswith("car faces inward"))
    assert chk["ok"] is False and chk["advisory"] is True and "allowed" in chk["detail"]
    assert rd["ok"] is True, "any start pose is the operator's call"


def _up_rig(monkeypatch, cli, running=None):
    """cmd_up with every remote step recorded instead of run: what it starts, in order."""
    calls: list[str] = []
    cfg = types.SimpleNamespace(
        require_topology=lambda: None, model="models/rc16_hive_b", hotspot="hive-arena", esp="auto",
        throttle_limit="0.5", single=False, vision_addr_from_control="auto", cameras=[],
        preview_port=8090, feed_ports=[8091, 8092], dash_port=8080, tel_port=9871, ctl_port=9872,
        pose_port=9870, vision=types.SimpleNamespace(target="vision", host="10.42.0.1", python="python3"),
        control=types.SimpleNamespace(target="control", local=True, python="python3", tools_python="python3"))

    def run_on(role, script, **kw):
        calls.extend(ln.split()[0] + " " + ln.split()[1] for ln in script.splitlines()
                     if ln.startswith(("svc_start", "svc_stop")))
        return types.SimpleNamespace(stdout="", returncode=0)
    monkeypatch.setattr(cli, "local_head", lambda: ("x", "b", False))
    monkeypatch.setattr(cli, "resolve_fleet", lambda cfg, model, p: 3)
    monkeypatch.setattr(cli, "running_controller", lambda cfg: dict(running or {}))
    monkeypatch.setattr(cli, "ensure_tuned", lambda cfg: None)
    monkeypatch.setattr(cli, "_control_addr_from_vision", lambda cfg: "10.42.0.2")
    monkeypatch.setattr(cli, "run_on", run_on)
    monkeypatch.setattr(cli, "_ctl", lambda cfg, cmd: calls.append(cmd) or {})
    monkeypatch.setattr(cli, "hotspot_up", lambda cfg: calls.append("hotspot") or True)
    monkeypatch.setattr(cli, "hotspot_cars", lambda n, wait: calls.append("find cars") or
                        "10.43.0.10:8888,127.0.0.1:8901,127.0.0.1:8902")
    monkeypatch.setattr(cli, "hub_url", lambda cfg: "http://127.0.0.1:8080")
    state = {"vision": {"fps": 30.0, "mode": "1280x720@30"}, "control": None, "alerts": []}
    monkeypatch.setattr(cli, "fetch_state", lambda url: state)
    monkeypatch.setattr(cli.time, "sleep", lambda s: None)
    args = types.SimpleNamespace(model=None, pursuers=None, esp=None, wait=5.0, usb_board=None,
                                 restart=False, no_cars=False)
    return cfg, args, calls, state


def test_arena_start_brings_up_the_dashboard_and_camera_without_cars_hotspot_or_controller(monkeypatch, capsys):
    cli = _arena_cli(monkeypatch)
    cfg, args, calls, _state = _up_rig(monkeypatch, cli)
    args.no_cars = True
    cli.cmd_up(args, cfg)                                  # healthy with no controller: no SystemExit
    assert calls == ["svc_start hub", "svc_start vision", "svc_start feeds"]
    assert "press INITIALIZE" in capsys.readouterr().out
    # CALIBRATE after INITIALIZE: the controller keeps its cars, made DISARMED, never restarted
    cfg, args, calls, state = _up_rig(monkeypatch, cli, running={"esp": "10.43.0.10:8888"})
    args.no_cars = True
    state["control"] = {"state": "RUNNING", "cars": []}
    cli.cmd_up(args, cfg)
    assert calls == ["svc_start hub", "disarm", "svc_start vision", "svc_start feeds"]
    assert hubmod.Hub.JOBS["scan"][1][-1][0] == "up --no-cars", "CALIBRATE must not need a car"


def test_initialize_starts_the_dashboard_before_looking_for_cars_and_a_missing_car_does_not_stop_it(
        monkeypatch):
    cli = _arena_cli(monkeypatch)
    cfg, args, calls, state = _up_rig(monkeypatch, cli)
    state["control"] = {"state": "STALLED", "cars": []}
    cli.cmd_up(args, cfg)
    assert calls[:3] == ["svc_start hub", "hotspot", "find cars"], calls
    assert "svc_start controller" in calls and "svc_start vision" in calls
    # the hotspot failed: the controller still starts (manual drive, alerts), with silent slots
    cfg, args, calls, state = _up_rig(monkeypatch, cli)
    state["control"] = {"state": "STALLED", "cars": []}
    monkeypatch.setattr(cli, "hotspot_up", lambda cfg: calls.append("hotspot") or False)
    cli.cmd_up(args, cfg)
    assert "find cars" not in calls and "svc_start controller" in calls


def test_before_a_controller_reports_the_hub_counts_the_fleets_cars_and_names_them_like_the_map(rig):
    r = rig()
    r.hub.fleet = {"pursuers": 3, "tags": [1, 2, 3]}
    assert r.hub.n_cars(None) == 3, "a 3-car fleet with no controller yet is not a 1-car fleet"
    assert r.hub.n_cars({"n": 1}) == 1, "the running controller's model wins"
    assert hubmod.budget_total_ms(r.hub.n_cars(None)) == hubmod.BUDGET_TOTAL_MS_3CAR
    assert [r.hub.car(i) for i in range(3)] == ["P1 (tag 1)", "P2 (tag 2)", "P3 (tag 3)"]


def test_a_camera_service_tracking_another_car_count_than_the_controller_is_an_error(rig):
    r = rig()
    three_cars(r)
    r.vision["vehicles"] = [x for x in r.vision["vehicles"] if x["role"] in ("P1", "EVADER")]
    time.sleep(0.3)                               # controller: 3 cars; camera service: P1 only
    assert any("camera service tracks 1 car(s) but the controller drives 3" in a["text"]
               for a in r.state()["alerts"] if a["level"] == "error")


def test_a_lost_pose_feed_says_which_tag_dropped_out(rig):
    r = rig()
    assert r.post("/api/arm")[0] == 200
    time.sleep(0.4)
    r.vision["vehicles"][0].update(seen=False)
    r.control.update(state="STALLED", stall_reason="no pose frames")
    time.sleep(1.8)
    assert "P1 not seen" in r.state()["run"]["halt_reason"]


def test_a_cached_address_another_car_now_holds_is_not_reused(monkeypatch, tmp_path):
    cli = _arena_cli(monkeypatch)
    cache, t = tmp_path / "cars.json", [0.0]

    def clock():
        t[0] += 1.0
        return t[0]
    cache.write_text('{"0": "10.43.0.10", "1": "10.43.0.11", "2": "10.43.0.12"}')
    # DHCP reshuffled: car 0 now answers from car 1's old address, car 1 is off
    esp = cli.hotspot_cars(3, 3.0, lambda timeout_s: {0: {"ip": "10.43.0.11", "car": 0},
                                                       2: {"ip": "10.43.0.12", "car": 2}}, cache, clock)
    assert esp == "10.43.0.11:8888,127.0.0.1:8901,10.43.0.12:8888"
    sys.path.insert(0, str(ROOT))
    from pc_controller.esp_link import parse_targets
    assert len(parse_targets(esp)) == 3
    assert json.loads(cache.read_text()) == {"0": "10.43.0.11", "2": "10.43.0.12"}


def test_a_run_where_no_car_can_move_any_more_ends(rig):
    r = rig()
    three_cars(r)
    time.sleep(0.3)
    assert r.post("/api/arm")[0] == 200
    time.sleep(0.4)
    r.control["lost"] = [1]                       # one tag lost: that car stops, the run goes on
    time.sleep(1.0)
    assert r.state()["run"]["armed_at"] is not None and "disarm" not in r.fc.cmds
    r.control["lost"] = [0, 1, 2]                 # no car left that can move
    time.sleep(2.8)
    assert "disarm" in r.fc.cmds and "no car left in play" in r.state()["run"]["halt_reason"]


def test_arena_go_arms_through_starts_checks_and_watchdog_not_around_them(rig, monkeypatch, capsys):
    import subprocess as sp
    cli = _arena_cli(monkeypatch)
    r = rig()
    port = int(r.base.rsplit(":", 1)[1])
    cfg = types.SimpleNamespace(require_topology=lambda: None, dash_port=port,
                                control=types.SimpleNamespace(tools_python=sys.executable))
    monkeypatch.setattr(cli, "run_on", lambda role, script, **kw: sp.run(
        ["bash", "-c", script], capture_output=True, text=True, timeout=20))
    r.vision["vehicles"][0].update(seen=False)            # not ready: START refuses, so must go
    time.sleep(0.3)
    with pytest.raises(SystemExit):
        cli.cmd_go(types.SimpleNamespace(), cfg)
    assert "arm" not in r.fc.cmds
    r.vision["vehicles"][0].update(seen=True)
    time.sleep(0.3)
    cli.cmd_go(types.SimpleNamespace(), cfg)
    assert "arm" in r.fc.cmds and r.state()["run"]["armed_at"] is not None, "armed, with the run watchdog"
