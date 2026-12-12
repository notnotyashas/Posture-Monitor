"""
posture_monitor.py - webcam posture monitor

Sit up straight, calibrate once, and the script warns you (desktop notification)
when you've been slouching for more than a few seconds. When you quit, it prints
a summary of the session (how long you slouched, number of alerts, ...) and adds
a line to a history file so you can compare sessions.

Install (Python 3.9-3.12):
    pip install "mediapipe==0.10.14" plyer

Run:
    python posture_monitor.py               # with preview window
    python posture_monitor.py --headless    # no window, runs in the background
    python posture_monitor.py --recalibrate # force a fresh calibration
    python posture_monitor.py --history     # show past sessions and exit

Keys (preview window): c = recalibrate, p = pause/resume, s = stats so far,
                       q / Esc = quit

What it checks (all compared against your calibrated "good" posture):
  1. Neck height  - vertical nose-to-shoulder distance divided by shoulder width.
                    Drops when your head sinks / you hunch. Dividing by shoulder
                    width means moving closer to or further from the camera
                    doesn't cause false alarms.
  2. Head drop    - how far your nose has moved down in the frame, measured in
                    shoulder-widths (catches sinking down in the chair).
  3. Shoulder tilt- angle of the line between your shoulders (leaning sideways).
  4. Head forward - ear-to-ear width divided by shoulder width. Grows when you
                    poke your head toward the screen ("tech neck").
"""

import argparse
import csv
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp

if not hasattr(mp, "solutions"):
    sys.exit('This MediaPipe version lacks the pose solution. Run: pip install "mediapipe==0.10.14"')

mp_pose = mp.solutions.pose
LM = mp_pose.PoseLandmark

CALIB_FILE = Path.home() / ".posture_monitor_calibration.json"
HISTORY_FILE = Path.home() / "posture_monitor_history.csv"

# --------------------------------------------------------------------------
# Tunable thresholds - loosen them if you get too many alerts, tighten if too few
# --------------------------------------------------------------------------
THRESHOLDS = {
    "neck_drop": 0.15,      # neck height may shrink by 15% of calibrated value
    "head_drop": 0.25,      # nose may move down by 0.25 shoulder-widths
    "tilt": 8.0,            # shoulder line may tilt by 8 degrees
    "forward": 0.15,        # face may appear 15% bigger relative to shoulders
}
CALIB_SAMPLES = 30          # frames averaged during calibration
SMOOTHING = 0.3             # EMA factor (0..1, lower = smoother but slower)
MIN_VISIBILITY = 0.5        # ignore frames where key landmarks are unclear
MAX_FRAME_GAP = 2.0         # gaps longer than this (e.g. laptop asleep) aren't counted in stats


# --------------------------------------------------------------------------
# Notifications
# --------------------------------------------------------------------------
def notify(title, message):
    """Show a desktop notification; fall back to a beep + console message."""
    system = platform.system()
    try:
        if system == "Darwin":
            subprocess.run(["osascript", "-e",
                            f'display notification "{message}" with title "{title}" sound name "Ping"'],
                           check=False)
            return
        if system == "Linux":
            subprocess.run(["notify-send", "-u", "normal", title, message], check=False)
            return
    except FileNotFoundError:
        pass
    try:
        from plyer import notification
        notification.notify(title=title, message=message, app_name="Posture Monitor", timeout=5)
        if system == "Windows":
            import winsound
            winsound.MessageBeep()
        return
    except Exception:
        pass
    print(f"\a[{time.strftime('%H:%M:%S')}] {title}: {message}")


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------
def extract_metrics(landmarks, w, h):
    """Turn MediaPipe landmarks into scale-independent posture measurements."""
    def pt(idx):
        lm = landmarks[idx]
        return np.array([lm.x * w, lm.y * h]), lm.visibility

    nose, v_nose = pt(LM.NOSE)
    l_sh, v_ls = pt(LM.LEFT_SHOULDER)
    r_sh, v_rs = pt(LM.RIGHT_SHOULDER)
    l_ear, v_le = pt(LM.LEFT_EAR)
    r_ear, v_re = pt(LM.RIGHT_EAR)

    if min(v_nose, v_ls, v_rs) < MIN_VISIBILITY:
        return None

    shoulder_w = float(np.linalg.norm(l_sh - r_sh))
    if shoulder_w < 10:  # too small / garbage detection
        return None

    mid = (l_sh + r_sh) / 2
    dx, dy = l_sh - r_sh
    tilt = math.degrees(math.atan2(dy, abs(dx)))  # ~0 when level, sign = which side is lower

    face_ratio = None
    if min(v_le, v_re) >= MIN_VISIBILITY:
        face_ratio = float(np.linalg.norm(l_ear - r_ear)) / shoulder_w

    return {
        "neck": float(mid[1] - nose[1]) / shoulder_w,
        "nose_y": float(nose[1]),
        "shoulder_w": shoulder_w,
        "tilt": tilt,
        "face_ratio": face_ratio,
        "_pts": {"nose": nose, "l_sh": l_sh, "r_sh": r_sh, "mid": mid,
                 "l_ear": l_ear if v_le >= MIN_VISIBILITY else None,
                 "r_ear": r_ear if v_re >= MIN_VISIBILITY else None},
    }


def smooth(prev, new):
    """Exponential moving average over the numeric metrics."""
    if prev is None:
        return dict(new)
    out = dict(new)
    for k, v in new.items():
        if k.startswith("_") or v is None or prev.get(k) is None:
            continue
        out[k] = prev[k] + SMOOTHING * (v - prev[k])
    return out


def build_reference(samples):
    ref = {}
    for key in ("neck", "nose_y", "shoulder_w", "tilt"):
        ref[key] = float(np.median([s[key] for s in samples]))
    faces = [s["face_ratio"] for s in samples if s["face_ratio"] is not None]
    ref["face_ratio"] = float(np.median(faces)) if faces else None
    return ref


def evaluate(m, ref):
    """Return {check_name: (value, threshold, is_bad)}."""
    checks = {
        "neck_drop": 1 - m["neck"] / ref["neck"],
        "head_drop": (m["nose_y"] - ref["nose_y"]) / ref["shoulder_w"],
        "tilt": abs(m["tilt"] - ref["tilt"]),
    }
    if m["face_ratio"] is not None and ref.get("face_ratio"):
        checks["forward"] = m["face_ratio"] / ref["face_ratio"] - 1
    return {k: (v, THRESHOLDS[k], v > THRESHOLDS[k]) for k, v in checks.items()}


REASONS = {
    "neck_drop": "head sinking / hunching",
    "head_drop": "sinking in your chair",
    "tilt": "leaning to one side",
    "forward": "head pushed forward",
}


# --------------------------------------------------------------------------
# Session statistics
# --------------------------------------------------------------------------
def fmt_dur(seconds):
    """1h 02m 05s / 4m 09s / 37s"""
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m {s:02d}s"
    if m:
        return f"{m}m {s:02d}s"
    return f"{s}s"


def pct(part, whole):
    return 100.0 * part / whole if whole > 0 else 0.0


class SessionStats:
    """
    Keeps track of how the session went. Call tick() once per frame with the
    current mode:
        "good"   - sitting well
        "slouch" - at least one check failing (pass the failing check names)
        "away"   - can't see you (left the desk, out of frame)
        "paused" - paused with 'p'
        "setup"  - calibration countdown / calibrating
    Each frame's time is added to that mode. Slouch "episodes" are continuous
    stretches of slouching; ones that last at least `sustained_after` seconds
    (the --delay value) are the ones that can trigger an alert, shorter ones
    are counted as brief dips.
    """

    MODES = ("good", "slouch", "away", "paused", "setup")

    def __init__(self, sustained_after):
        self.start = time.time()
        self.sustained_after = sustained_after
        self.last_tick = None
        self.time = {m: 0.0 for m in self.MODES}
        self.reason_time = {k: 0.0 for k in REASONS}
        self.episodes = []          # durations of finished slouch episodes
        self.current_episode = None  # running length of the episode in progress
        self.alerts = 0

    def tick(self, now, mode, bad_checks=()):
        dt = 0.0 if self.last_tick is None else now - self.last_tick
        self.last_tick = now
        if dt < 0 or dt > MAX_FRAME_GAP:  # computer slept / clock jumped
            dt = 0.0

        self.time[mode] += dt
        if mode == "slouch":
            for k in bad_checks:
                self.reason_time[k] += dt
            self.current_episode = (self.current_episode or 0.0) + dt
        else:
            self._close_episode()

    def alert(self):
        self.alerts += 1

    def _close_episode(self):
        if self.current_episode is not None:
            self.episodes.append(self.current_episode)
            self.current_episode = None

    def summary(self):
        """Numbers for the report / history file (includes any open episode)."""
        episodes = list(self.episodes)
        if self.current_episode is not None:
            episodes.append(self.current_episode)
        sustained = [e for e in episodes if e >= self.sustained_after]
        monitored = self.time["good"] + self.time["slouch"]
        worst = max(self.reason_time, key=self.reason_time.get)
        return {
            "start": self.start,
            "length": time.time() - self.start,
            "monitored": monitored,
            "good": self.time["good"],
            "slouch": self.time["slouch"],
            "away": self.time["away"],
            "paused": self.time["paused"],
            "setup": self.time["setup"],
            "slouch_pct": pct(self.time["slouch"], monitored),
            "alerts": self.alerts,
            "episodes": len(sustained),
            "brief_dips": len(episodes) - len(sustained),
            "longest": max(episodes, default=0.0),
            "avg_episode": sum(sustained) / len(sustained) if sustained else 0.0,
            "reason_time": dict(self.reason_time),
            "worst": worst if self.reason_time[worst] > 0 else None,
        }

    def live_line(self):
        s = self.summary()
        return (f"Slouching {s['slouch_pct']:.0f}% of {fmt_dur(s['monitored'])}"
                f"  |  alerts: {s['alerts']}  |  longest: {fmt_dur(s['longest'])}")

    def report(self):
        s = self.summary()
        mon = s["monitored"]
        lines = [
            "",
            "=" * 48,
            " POSTURE SESSION SUMMARY",
            "=" * 48,
            f" Started            {time.strftime('%Y-%m-%d %H:%M', time.localtime(s['start']))}",
            f" Session length     {fmt_dur(s['length'])}",
            f" Time monitored     {fmt_dur(mon)}",
        ]
        if mon <= 0:
            lines += [" (No posture was measured this session.)", "=" * 48]
            return "\n".join(lines)
        lines += [
            f"   good posture     {fmt_dur(s['good']):>12}  ({pct(s['good'], mon):.0f}%)",
            f"   slouching        {fmt_dur(s['slouch']):>12}  ({s['slouch_pct']:.0f}%)",
            "",
            f" Alerts sent        {s['alerts']}",
            f" Slouch episodes    {s['episodes']}  (lasting {self.sustained_after:g}s or more)",
            f" Brief dips         {s['brief_dips']}  (shorter than {self.sustained_after:g}s)",
            f" Longest slouch     {fmt_dur(s['longest'])}",
            f" Average episode    {fmt_dur(s['avg_episode'])}",
        ]
        if s["worst"]:
            lines += ["", " What went wrong (time each check failed):"]
            for k, t in sorted(s["reason_time"].items(), key=lambda kv: -kv[1]):
                if t > 0:
                    lines.append(f"   {REASONS[k]:<24}{fmt_dur(t):>10}  ({pct(t, mon):.0f}%)")
            lines.append("   (checks can fail at the same time, so these can add up to more than the slouch total)")
        other = [(n, s[k]) for n, k in (("Away / not visible", "away"), ("Paused", "paused"),
                                       ("Calibrating", "setup")) if s[k] >= 1]
        if other:
            lines.append("")
            for name, t in other:
                lines.append(f" {name:<19}{fmt_dur(t)}")
        lines.append("=" * 48)
        return "\n".join(lines)


HISTORY_FIELDS = ["date", "start_time", "session_min", "monitored_min", "good_pct",
                  "slouch_pct", "slouch_min", "alerts", "episodes", "brief_dips",
                  "longest_slouch_s", "main_issue"]


def read_history():
    if not HISTORY_FILE.exists():
        return []
    with HISTORY_FILE.open(newline="") as f:
        return list(csv.DictReader(f))


def save_history(stats):
    """Append this session to the history CSV (opens fine in Excel / Sheets)."""
    s = stats.summary()
    if s["monitored"] < 1:
        return None
    start = time.localtime(s["start"])
    row = {
        "date": time.strftime("%Y-%m-%d", start),
        "start_time": time.strftime("%H:%M", start),
        "session_min": f"{s['length'] / 60:.1f}",
        "monitored_min": f"{s['monitored'] / 60:.1f}",
        "good_pct": f"{100 - s['slouch_pct']:.1f}",
        "slouch_pct": f"{s['slouch_pct']:.1f}",
        "slouch_min": f"{s['slouch'] / 60:.1f}",
        "alerts": s["alerts"],
        "episodes": s["episodes"],
        "brief_dips": s["brief_dips"],
        "longest_slouch_s": f"{s['longest']:.0f}",
        "main_issue": REASONS[s["worst"]] if s["worst"] else "",
    }
    previous = read_history()
    new_file = not HISTORY_FILE.exists()
    with HISTORY_FILE.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)
    return previous[-1] if previous else None


def compare_with(prev, stats):
    """One line comparing this session with the previous one."""
    s = stats.summary()
    try:
        before = float(prev["slouch_pct"])
    except (KeyError, TypeError, ValueError):
        return None
    diff = s["slouch_pct"] - before
    if abs(diff) < 1:
        trend = "about the same as"
    elif diff < 0:
        trend = f"{-diff:.0f} points better than"
    else:
        trend = f"{diff:.0f} points worse than"
    return (f" Slouching {s['slouch_pct']:.0f}% this session - {trend} last time "
            f"({before:.0f}% on {prev['date']} {prev['start_time']}).")


def print_history(n=10):
    rows = read_history()
    if not rows:
        print(f"No sessions recorded yet ({HISTORY_FILE}).")
        return
    print(f"Last {min(n, len(rows))} of {len(rows)} sessions ({HISTORY_FILE}):\n")
    print(f"{'date':<11}{'start':<7}{'monitored':>10}{'slouch':>8}{'alerts':>8}{'longest':>9}  main issue")
    for r in rows[-n:]:
        print(f"{r['date']:<11}{r['start_time']:<7}{r['monitored_min'] + ' min':>10}"
              f"{r['slouch_pct'] + '%':>8}{r['alerts']:>8}{fmt_dur(float(r['longest_slouch_s'])):>9}"
              f"  {r['main_issue']}")
    total_mon = sum(float(r["monitored_min"]) for r in rows)
    total_slouch = sum(float(r["slouch_min"]) for r in rows)
    print(f"\nAll time: slouching {pct(total_slouch, total_mon):.0f}% of "
          f"{fmt_dur(total_mon * 60)} monitored, {sum(int(r['alerts']) for r in rows)} alerts.")


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------
def draw(frame, m, results, status, color, stats_line=""):
    if m is not None:
        p = m["_pts"]
        to_i = lambda a: tuple(int(x) for x in a)
        cv2.line(frame, to_i(p["l_sh"]), to_i(p["r_sh"]), color, 3)
        cv2.line(frame, to_i(p["mid"]), to_i(p["nose"]), color, 2)
        for key in ("nose", "l_sh", "r_sh", "l_ear", "r_ear"):
            if p[key] is not None:
                cv2.circle(frame, to_i(p[key]), 5, color, -1)

    cv2.rectangle(frame, (0, 0), (frame.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(frame, status, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    y = 60
    for name, (val, thr, bad) in (results or {}).items():
        c = (0, 0, 255) if bad else (0, 200, 0)
        unit = " deg" if name == "tilt" else ""
        cv2.putText(frame, f"{name}: {val:+.2f}{unit} (limit {thr}{unit})", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, c, 2)
        y += 24

    fh = frame.shape[0]
    cv2.rectangle(frame, (0, fh - 54), (frame.shape[1], fh), (0, 0, 0), -1)
    if stats_line:
        cv2.putText(frame, stats_line, (10, fh - 34), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    cv2.putText(frame, "c: recalibrate  p: pause  s: stats  q: quit", (10, fh - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


# --------------------------------------------------------------------------
# Main loop
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Webcam posture monitor")
    ap.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    ap.add_argument("--headless", action="store_true", help="run without a preview window")
    ap.add_argument("--recalibrate", action="store_true", help="ignore saved calibration")
    ap.add_argument("--delay", type=float, default=5.0,
                    help="seconds of continuous bad posture before alerting (default 5)")
    ap.add_argument("--cooldown", type=float, default=30.0,
                    help="minimum seconds between alerts (default 60)")
    ap.add_argument("--fps", type=float, default=10.0,
                    help="frames analysed per second; lower = less CPU (default 10)")
    ap.add_argument("--no-log", action="store_true",
                    help="don't add this session to the history file")
    ap.add_argument("--history", action="store_true",
                    help="show past sessions and exit")
    args = ap.parse_args()

    if args.history:
        print_history()
        return

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        sys.exit(f"Could not open camera {args.camera}. Try --camera 1, or check camera permissions.")

    ref = None
    if CALIB_FILE.exists() and not args.recalibrate:
        ref = json.loads(CALIB_FILE.read_text())
        print(f"Loaded calibration from {CALIB_FILE}. Press 'c' to recalibrate.")

    # state: "countdown" -> "calibrating" -> "monitoring"
    state = "monitoring" if ref else "countdown"
    countdown_end = time.time() + 3
    samples = []
    smoothed = None
    bad_since = None
    last_alert = 0.0
    paused = False
    frame_interval = 1.0 / args.fps
    stats = SessionStats(sustained_after=args.delay)

    if state == "countdown":
        print("Sit up straight - calibrating in 3 seconds...")

    with mp_pose.Pose(model_complexity=0, min_detection_confidence=0.5,
                      min_tracking_confidence=0.5) as pose:
        try:
            while True:
                t0 = time.time()
                ok, frame = cap.read()
                if not ok:
                    print("Camera frame not received; retrying...")
                    time.sleep(0.5)
                    continue

                frame = cv2.flip(frame, 1)  # mirror view, feels natural
                h, w = frame.shape[:2]
                metrics, results = None, None
                status, color = "", (255, 255, 255)

                if not paused:
                    res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    if res.pose_landmarks:
                        raw = extract_metrics(res.pose_landmarks.landmark, w, h)
                        if raw is not None:
                            smoothed = smooth(smoothed, raw)
                            metrics = smoothed
                    if metrics is None:
                        smoothed = None

                now = time.time()
                if paused:
                    status, color = "PAUSED", (200, 200, 200)
                    bad_since = None
                    stats.tick(now, "paused")

                elif state == "countdown":
                    remaining = countdown_end - now
                    status, color = f"Sit up straight... calibrating in {max(0, remaining):.0f}", (0, 255, 255)
                    if remaining <= 0:
                        state, samples = "calibrating", []
                    stats.tick(now, "setup")

                elif state == "calibrating":
                    status, color = f"Calibrating... hold still ({len(samples)}/{CALIB_SAMPLES})", (0, 255, 255)
                    if metrics is not None:
                        samples.append(metrics)
                    if len(samples) >= CALIB_SAMPLES:
                        ref = build_reference(samples)
                        CALIB_FILE.write_text(json.dumps(ref, indent=2))
                        print(f"Calibration saved to {CALIB_FILE}")
                        state, bad_since = "monitoring", None
                    stats.tick(now, "setup")

                elif metrics is None:
                    status, color = "Can't see you clearly (face + both shoulders needed)", (0, 165, 255)
                    bad_since = None
                    stats.tick(now, "away")

                else:
                    results = evaluate(metrics, ref)
                    bad_checks = [k for k, (_, _, bad) in results.items() if bad]
                    problems = [REASONS[k] for k in bad_checks]
                    if problems:
                        stats.tick(now, "slouch", bad_checks)
                        bad_since = bad_since or now
                        held = now - bad_since
                        status = f"SLOUCHING ({held:.0f}s): {', '.join(problems)}"
                        color = (0, 0, 255)
                        if held >= args.delay and now - last_alert >= args.cooldown:
                            notify("Check your posture!", "Looks like: " + ", ".join(problems))
                            last_alert = now
                            stats.alert()
                    else:
                        stats.tick(now, "good")
                        bad_since = None
                        status, color = "Good posture", (0, 200, 0)

                if not args.headless:
                    draw(frame, metrics, results, status, color, stats.live_line())
                    cv2.imshow("Posture Monitor", frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    if key == ord("p"):
                        paused = not paused
                    if key == ord("s"):
                        print(stats.report())
                    if key == ord("c"):
                        state, countdown_end = "countdown", time.time() + 3
                        print("Recalibrating - sit up straight...")

                elapsed = time.time() - t0
                if elapsed < frame_interval:
                    time.sleep(frame_interval - elapsed)
        except KeyboardInterrupt:
            pass
        finally:
            cap.release()
            cv2.destroyAllWindows()
            print(stats.report())
            if not args.no_log:
                try:
                    prev = save_history(stats)
                    if prev:
                        line = compare_with(prev, stats)
                        if line:
                            print(line)
                    if stats.summary()["monitored"] >= 1:
                        print(f" Saved to {HISTORY_FILE}  (see all: python posture_monitor.py --history)")
                except OSError as e:
                    print(f" Couldn't save session history: {e}")
            print("Posture monitor stopped.")


if __name__ == "__main__":
    main()
