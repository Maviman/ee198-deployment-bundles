"""Behavioural tests of the real-time control loop (pc_controller.realtime),
over real UDP sockets on localhost, with the real ONNX policy:

    cd portable_n1_controller && python -m pytest tests -q

Each test runs the loop in a thread, plays pose frames at it the way the
vision service does (one per camera frame, with ``seq``/``lat``), and
listens as a car would.

Every test runs twice: with the car on UDP, and with the car on a UART cable
(a pseudo-terminal opened by pyserial, ``--esp serial:...``). The failsafe
behaviour -- E-stop on silence, on stale poses, on disarm; re-arm on resume --
must be identical whichever way the car is wired, so it is the same tests
rather than look-alikes. The serial runs are skipped where pyserial is absent.
"""

from __future__ import annotations

import importlib.util
import json
import socket
import sys
import threading
import time
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from pc_controller.esp_link import EspLink  # noqa: E402
from pc_controller.loops import make_loop  # noqa: E402
from pc_controller.portable_loop import PortableLoop  # noqa: E402
from pc_controller import realtime  # noqa: E402
from pc_controller.realtime import run_realtime  # noqa: E402
from pc_controller.serial_link import SerialTarget  # noqa: E402
from serial_board import PtyBoard  # noqa: E402


def free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class Car:
    """Records every command packet; ACKs like the firmware."""

    def __init__(self) -> None:
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.settimeout(0.05)
        self.port = self.sock.getsockname()[1]
        self.packets: list[tuple[float, dict]] = []
        self.stop = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        while not self.stop.is_set():
            try:
                raw, addr = self.sock.recvfrom(4096)
            except (socket.timeout, ConnectionResetError, OSError):
                continue
            pkt = json.loads(raw)
            self.packets.append((time.perf_counter(), pkt))
            self.sock.sendto(json.dumps({"ack": pkt["seq"], "car": 0, "applied": True,
                                         "slot": True, "rssi": -40}).encode(), addr)


class SerialCar:
    """The same recorder as Car, with the car on a UART cable: a pty, and every
    command packet arrives as a line. ``packets`` has Car's shape."""

    def __init__(self) -> None:
        self.board = PtyBoard()
        self.path = self.board.path
        self.stop = types.SimpleNamespace(set=self.board.close)

    @property
    def packets(self) -> list[tuple[float, dict]]:
        return self.board.packets


class Harness:
    def __init__(self, *, start_disarmed=False, max_pose_age_s=0.15, transport="udp",
                 hold_radius=None, throttle_limit=None, model=None) -> None:
        self.transport = transport
        self.hold_radius = hold_radius
        self.throttle_limit = throttle_limit
        self.pose_port, self.ctl_port = free_port(), free_port()
        self.car = SerialCar() if transport == "serial" else Car()
        # `model`: a fleet model (3 cars); self.car is car 0 and sees every car's command
        self.loop = make_loop(str(ROOT / "models" / model)) if model else PortableLoop(str(ROOT / "models" / "n1_catch"))
        self.n = self.loop.policy.num_pursuers
        if transport == "serial":
            self.link = EspLink([SerialTarget(self.car.path)])
            self.link.wait_ready()          # the board proves its CAR_INDEX before anything is driven
        else:
            self.link = EspLink([("127.0.0.1", self.car.port)]
                                + [("127.0.0.1", free_port()) for _ in range(self.n - 1)])
        self.logs: list[str] = []
        self.halt = threading.Event()
        self.thread = threading.Thread(target=self._run, args=(start_disarmed, max_pose_age_s), daemon=True)
        self.thread.start()
        self.tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.seq = 0
        time.sleep(0.3)

    def _run(self, start_disarmed, max_pose_age_s) -> None:
        try:
            run_realtime(self.loop, self.link, pose_port=self.pose_port, control_port=self.ctl_port,
                         start_disarmed=start_disarmed, max_pose_age_s=max_pose_age_s,
                         log=self.logs.append, stop=self.halt, hold_radius=self.hold_radius,
                         throttle_limit=self.throttle_limit)
        except OSError:
            pass

    def frame(self, t: float, lat: float = 0.005, raw: bytes | None = None, poses=None, pursuers=None) -> None:
        """``poses`` = ((px, py, heading), (ex, ey, heading)) fixes both vehicles; ``pursuers``
        = every pursuer's (x, y, heading), or None for one whose tag is lost (partial frames)."""
        self.seq += 1
        if poses is not None:
            (px, py, ph), (ex, ey, eh) = poses
            pursuer, evader = {"x": px, "y": py, "heading": ph}, {"x": ex, "y": ey, "heading": eh}
        else:
            pursuer, evader = {"x": -0.5 + 0.1 * t, "y": 0.0, "heading": 0.0}, {"x": 0.5, "y": 0.2, "heading": 1.0}
        if pursuers is not None:
            pursuer = None
            fleet = [None if q is None else {"x": q[0], "y": q[1], "heading": q[2]} for q in pursuers]
        payload = raw or json.dumps({
            "t": t, "pursuers": fleet if pursuers is not None else [pursuer], "evader": evader,
            "seq": self.seq, "lat": lat}).encode()
        self.tx.sendto(payload, ("127.0.0.1", self.pose_port))

    def stream(self, seconds: float, fps: float = 30.0, **kw) -> None:
        start = time.perf_counter()
        n = 0
        while True:
            due = start + n / fps
            now = time.perf_counter()
            if now - start >= seconds:
                return
            if now < due:
                time.sleep(due - now)
            self.frame(time.perf_counter(), **kw)
            n += 1

    def command(self, cmd: str, **fields) -> dict:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.settimeout(2.0)
        s.sendto(json.dumps({"cmd": cmd, **fields}).encode(), ("127.0.0.1", self.ctl_port))
        return json.loads(s.recvfrom(1024)[0])

    def close(self) -> None:
        # Stop the loop first and only then release the link: a finished test must leave no thread
        # behind (a serial endpoint would keep retrying its old /dev/pts/N, which the next test's pty
        # may be reusing), and nothing may close the link out from under a loop that is mid-tick.
        self.halt.set()
        self.thread.join(timeout=3.0)
        assert not self.thread.is_alive(), "the control loop did not stop"
        self.link.close()
        self.tx.close()
        self.car.stop.set()


@pytest.fixture(params=["udp", "serial"])
def harness(request):
    if request.param == "serial" and importlib.util.find_spec("serial") is None:
        pytest.skip("pyserial is only needed for the serial transport")
    hs = []

    def make(**kw):
        h = Harness(transport=request.param, **kw)
        hs.append(h)
        return h
    yield make
    for h in hs:
        h.close()


def driving(packets):
    return [p for _t, p in packets if not p["estop"]]


def test_ticks_at_10hz_from_a_30fps_stream(harness):
    h = harness()
    h.stream(2.0)
    cmds = [(t, p) for t, p in h.car.packets if not p["estop"]]
    assert 16 <= len(cmds) <= 23, f"{len(cmds)} commands in 2 s at 30 fps; expected ~20 (10 Hz)"
    gaps = [b[0] - a[0] for a, b in zip(cmds, cmds[1:])]
    assert 0.08 < sum(gaps) / len(gaps) < 0.12


def test_disarmed_sends_only_estop_until_armed(harness):
    h = harness(start_disarmed=True)
    h.stream(0.6)
    assert h.car.packets and not driving(h.car.packets), "a disarmed controller moved a car"
    assert h.command("arm")["armed"] is True
    before = len(h.car.packets)
    h.stream(0.6)
    assert driving(h.car.packets[before:]), "armed but no drive commands"
    t_disarm = time.time()
    assert h.command("disarm")["armed"] is False
    h.stream(0.4)
    # The recorder can lag the wire (a pty hands bytes over through a kernel workqueue), so a drive
    # frame sent just BEFORE the disarm may be recorded just after it. What matters is order of
    # sending: once the first E-stop that follows driving has gone out, nothing but E-stops may follow
    # it, and it must have gone out at once. Packets carry their own send time and seq for this.
    seen = [p for _t, p in h.car.packets[before:]]
    assert [p["seq"] for p in seen] == sorted(p["seq"] for p in seen), "frames reordered or repeated"
    first_stop = next(i for i, p in enumerate(seen) if p["estop"] and any(not q["estop"] for q in seen[:i]))
    assert not [p for p in seen[first_stop:] if not p["estop"]], "still driving after disarm"
    assert seen[first_stop]["t"] - t_disarm < 0.15, "disarm did not E-stop immediately"


def test_stale_poses_are_never_acted_on_and_stop_the_cars(harness):
    h = harness(max_pose_age_s=0.15)
    h.stream(0.5)
    assert driving(h.car.packets)
    n = len(h.car.packets)
    t_stale = time.time()
    h.stream(0.8, lat=0.4)            # perception latency far over budget
    time.sleep(0.1)                   # let the last frames reach the recorder
    # Judged by send time (the packet's own "t"): a fresh frame's command sent before t_stale may
    # still be on its way to the recorder, but nothing sent after it may be a drive command.
    after_stale = [p for _t, p in h.car.packets if p["t"] > t_stale + 0.02]
    assert not [p for p in after_stale if not p["estop"]], "acted on a stale pose"
    assert any(p["estop"] for _t, p in h.car.packets[n:]), "no E-stop when only stale poses arrived"
    assert any("too old" in line for line in h.logs)


def test_silence_estops_then_rearms(harness):
    h = harness()
    h.stream(0.5)
    time.sleep(0.6)
    assert h.car.packets[-1][1]["estop"], "no E-stop after the pose feed went silent"
    n = len(h.car.packets)
    h.stream(0.5)
    assert driving(h.car.packets[n:]), "did not re-arm when frames resumed"


def moves(packets):
    """Drive packets (not E-stops) that actually ask for motion."""
    return [p for p in driving(packets) if any(abs(v) > 0.05 for pair in p["cmd"] for v in pair)]


def test_hold_zone_stands_still_inside_the_radius_and_follows_the_evader_out(harness):
    h = harness(hold_radius=0.6)
    far = ((-0.5, 0.0, 0.0), (0.5, 0.2, 1.0))      # 1.02 m apart, the car faces the evader: the policy drives
    near = ((0.2, 0.2, 0.0), (0.5, 0.2, 1.0))      # 0.30 m apart: inside the zone
    h.stream(0.8, poses=far)
    assert moves(h.car.packets), "outside the zone the policy must drive"

    t_in = time.time()
    h.stream(0.9, poses=near)
    time.sleep(0.15)
    settled = [p for _t, p in h.car.packets if p["t"] > t_in + 0.3]    # past the first tick or two
    assert len([p for p in settled if not p["estop"]]) >= 3, \
        "inside the zone the car must stay ARMED and keep getting commands, not E-stops"
    assert all(p["cmd"] == [[0.0, 0.0]] for p in settled if not p["estop"]), "a held car was commanded to move"
    assert not any(p["estop"] for p in settled), "a held car must not be E-stopped: it is still active"

    t_out = time.time()
    h.stream(1.0, poses=far)
    time.sleep(0.15)
    assert moves([(0, p) for _t, p in h.car.packets if p["t"] > t_out + 0.3]), \
        "the car did not drive again once the evader was out of the zone"
    assert any("HOLD:" in line for line in h.logs) and any("RESUME" in line for line in h.logs)


def test_hold_zone_is_off_unless_asked_for(harness):
    h = harness()
    h.stream(0.9, poses=((0.2, 0.2, 0.0), (0.5, 0.2, 1.0)))
    assert not any("HOLD" in line for line in h.logs)


def test_the_speed_cap_limits_every_throttle_and_leaves_steering_alone(harness):
    h = harness(throttle_limit=0.3)
    h.stream(1.0, poses=((-0.5, 0.0, 0.0), (0.5, 0.2, 1.0)))   # the car faces the evader: full throttle
    thr = [pair[0] for p in driving(h.car.packets) for pair in p["cmd"]]
    assert thr and max(abs(v) for v in thr) <= 0.3 + 1e-6 and max(thr) > 0.25, thr
    assert any("SPEED CAP" in line for line in h.logs)


def test_a_parked_car_is_stopped_but_not_estopped_until_the_next_arm(harness):
    h = harness()
    far = ((-0.5, 0.0, 0.0), (0.5, 0.2, 1.0))
    h.stream(0.6, poses=far)
    assert moves(h.car.packets)
    assert h.command("park", car=0)["parked"] == [0]
    assert "error" in h.command("park", car=5)
    t_park = time.time()
    h.stream(0.8, poses=far)
    time.sleep(0.15)
    after = [p for _t, p in h.car.packets if p["t"] > t_park + 0.25]
    assert after and all(not p["estop"] and p["cmd"] == [[0.0, 0.0]] for p in after), \
        "a parked car must get [0, 0] (wheels centred, motor off), not a drive command"
    assert any("PARKED" in line for line in h.logs)
    h.command("arm")                                   # a new run starts with every car in play
    t_arm = time.time()
    h.stream(0.8, poses=far)
    assert moves([(0, p) for _t, p in h.car.packets if p["t"] > t_arm + 0.25])


def test_malformed_frames_are_skipped_not_fatal(harness):
    h = harness()
    for _ in range(5):
        h.frame(0.0, raw=b"{not json")
        h.frame(0.0, raw=b'{"t": 1, "pursuers": []}')
    h.stream(0.5)
    assert h.thread.is_alive()
    assert driving(h.car.packets)



# ------------------------------------------------------- manual drive (2026-11-13) ----
def test_manual_drive_reaches_the_car_without_any_poses_and_stops_on_its_deadman(harness):
    h = harness(start_disarmed=True)                  # no pose frames at all: the camera can be off
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 0.5:             # the dashboard refreshes at ~10 Hz
        assert h.command("manual", thr=0.8, steer=-0.5)["manual"] is True
        time.sleep(0.1)
    drive = [p for _t, p in h.car.packets if not p["estop"]]
    assert len(drive) >= 6, "manual commands go out at 20 Hz"
    assert all(p["cmd"][0] == [0.8, -0.5] for p in drive)
    n = len(h.car.packets)
    time.sleep(0.6)                                   # the page stopped refreshing
    after = [p for _t, p in h.car.packets[n:]]
    assert after and after[-1]["estop"], "deadman: E-stop once the commands stop"
    assert any("MANUAL DRIVE stopped" in line for line in h.logs)


def test_manual_drive_is_refused_while_armed_and_ended_by_stop_or_arm(harness):
    h = harness(start_disarmed=False)
    reply = h.command("manual", thr=1.0, steer=0.0)
    assert "error" in reply and reply["manual"] is False, "never while the policy drives"
    h.command("disarm")
    time.sleep(realtime.MANUAL_REARM_S)               # a STOP refuses manual drive briefly (below)
    assert h.command("manual", thr=0.5, steer=0.0)["manual"] is True
    assert h.command("disarm")["manual"] is False, "STOP ends manual drive"
    time.sleep(realtime.MANUAL_REARM_S)
    assert h.command("manual", thr=0.5, steer=0.0)["manual"] is True
    assert h.command("manual_off")["manual"] is False
    time.sleep(0.15)
    assert h.car.packets[-1][1]["estop"], "manual off = E-stop"


def test_manual_values_are_clamped_and_garbage_is_zero(harness):
    h = harness(start_disarmed=True)
    h.command("manual", thr=5, steer="left")
    time.sleep(0.15)
    drive = [p for _t, p in h.car.packets if not p["estop"]]
    assert drive and drive[-1]["cmd"][0] == [1.0, 0.0]


def test_a_stop_from_elsewhere_is_not_undone_by_the_page_still_sending(harness):
    """STOP / `arena halt` / `arena up` / FLASH CAR disarm the controller while the dashboard is
    still in MANUAL DRIVE and refreshing at 10 Hz. The page's next refresh must be refused, not
    start manual drive again (2026-12-03 15:29:54 and 15:31:53: "ended by STOP" then "on")."""
    h = harness(start_disarmed=True)
    assert h.command("manual", thr=0.6, steer=0.0)["manual"] is True
    h.command("disarm")                                   # STOP from anywhere but this page
    reply = h.command("manual", thr=0.6, steer=0.0)       # the page's next refresh, W still held
    assert reply["manual"] is False and "error" in reply, "STOP ended it; a refresh must not restart it"
    time.sleep(0.15)
    assert h.car.packets[-1][1]["estop"], "the car stays stopped"
    assert sum(line.startswith("MANUAL DRIVE on") for line in h.logs) == 1
    time.sleep(realtime.MANUAL_REARM_S)
    assert h.command("manual", thr=0.6, steer=0.0)["manual"] is True, "a deliberate new start works"


def test_a_late_command_cannot_overtake_manual_off(harness):
    """The page's last refresh can still be in flight when MANUAL DRIVE: OFF is clicked."""
    h = harness(start_disarmed=True)
    assert h.command("manual", thr=0.6, steer=0.0)["manual"] is True
    assert h.command("manual_off")["manual"] is False
    assert h.command("manual", thr=0.6, steer=0.0)["manual"] is False
    time.sleep(0.15)
    assert h.car.packets[-1][1]["estop"]


def test_with_three_cars_a_lost_tag_stops_only_that_car_and_the_others_play_on():
    """Vision sends a lost car's pose as null (partial frames). Before, any of the four tags
    dropping out silenced the frame and E-stopped all three cars; now only that car stops."""
    h = Harness(model="rc16_hive_b")
    try:
        cars = [(-0.6, -0.6, 0.5), (0.0, -0.7, 1.2), (0.6, -0.6, 2.0)]
        h.stream(0.8, pursuers=cars)
        t_lost = time.perf_counter()
        h.stream(0.8, pursuers=[cars[0], None, cars[2]])           # P2's tag lost
        during = [p for t, p in h.car.packets if t > t_lost + 0.2]
        assert during and not any(p["estop"] for p in during), "one lost tag must not E-stop the fleet"
        assert all(p["cmd"][1] == [0.0, 0.0] for p in during), "the lost car itself stops"
        assert any(p["cmd"][0] != [0.0, 0.0] or p["cmd"][2] != [0.0, 0.0] for p in during), \
            "the other cars play on"
        assert any("P2) tag LOST" in line for line in h.logs)
        h.stream(0.6, pursuers=cars)
        assert any("P2) tag back" in line for line in h.logs)
        # the evader lost, or every car: no frame at all, the old fleet-wide stall
        t_all = time.perf_counter()
        h.stream(0.6, pursuers=[None, None, None])
        assert any(p["estop"] for t, p in h.car.packets if t > t_all)
        assert any("POSE FEED STALLED" in line for line in h.logs)
    finally:
        h.close()


def test_a_car_never_seen_holds_the_fleet_and_says_which():
    h = Harness(model="rc16_hive_b")
    try:
        h.stream(0.7, pursuers=[(-0.6, -0.6, 0.5), None, (0.6, -0.6, 2.0)])
        assert not any(not p["estop"] for _t, p in h.car.packets), "nothing drives before every car was seen"
        assert any("P2 not seen yet" in line for line in h.logs)
    finally:
        h.close()
