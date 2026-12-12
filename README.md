POSTURE MONITOR
===============

Watches your posture through your webcam and sends you a desktop
notification when you've been slouching for a few seconds.

How it works: you sit up straight once so it can learn your good posture
(calibration). After that, it compares your head and shoulder position
against that reference and warns you when you drift too far from it.

Everything runs on your own computer. No video is saved or sent anywhere.


WHAT YOU NEED
-------------
- A webcam
- Python 3.9, 3.10, 3.11 or 3.12
  (3.13 and newer will NOT work, because MediaPipe doesn't support them at the time of making this)

Check your version:
    Mac:      python3 --version
    Windows:  py --version

If you don't have a supported version, install Python 3.12:
    Mac:      brew install python@3.12    (or download it from python.org)
    Windows:  download it from python.org. During setup, tick
              "Add python.exe to PATH".


SETUP (one time only)
---------------------
1. Put posture_monitor.py in a folder, for example "PostureMonitor".

2. Open a terminal in that folder:
    Mac:      open Terminal, type "cd " (with a space), drag the folder
              into the window, and press Enter.
    Windows:  open the folder in File Explorer, click the address bar,
              type "cmd" and press Enter.

3. Create a virtual environment and install the required packages:

    Mac:
        python3 -m venv venv
        source venv/bin/activate
        pip install "mediapipe==0.10.14" plyer

    Windows:
        py -3.12 -m venv venv
        venv\Scripts\activate
        pip install "mediapipe==0.10.14" plyer

   (On Mac, if python3 is version 3.13 or newer, use "python3.12"
   in the first line instead of "python3".)


RUNNING IT
----------
Every time you want to use it, open a terminal in the folder and run:

    Mac:
        source venv/bin/activate
        python posture_monitor.py

    Windows:
        venv\Scripts\activate
        python posture_monitor.py

The first time you run it:
  - Allow camera access when asked.
    Mac: if you missed the prompt, go to System Settings > Privacy &
    Security > Camera, turn on Terminal, and restart Terminal.
  - Sit up straight. After a 3-second countdown, it measures your good
    posture for about 3 seconds. This is saved, so you only do it once.


CONTROLS (in the video window)
------------------------------
    c        recalibrate (sit up straight first)
    p        pause / resume
    q / Esc  quit

If you use --headless (no window), press Ctrl+C in the terminal to quit.


USEFUL OPTIONS
--------------
    python posture_monitor.py --headless       no video window, uses less battery
    python posture_monitor.py --fps 2          analyse fewer frames, uses less battery
    python posture_monitor.py --delay 10       wait 10 s of slouching before alerting (default 5)
    python posture_monitor.py --cooldown 120   at least 120 s between alerts (default 60)
    python posture_monitor.py --camera 1       use a different camera
    python posture_monitor.py --recalibrate    start with a fresh calibration

You can combine options, for example:
    python posture_monitor.py --headless --fps 2

Recommended for laptops on battery: --headless --fps 2


WHAT IT CHECKS
--------------
  - Neck height:   your head sinking toward your shoulders (hunching)
  - Head drop:     sinking down in your chair
  - Shoulder tilt: leaning to one side
  - Head forward:  pushing your head toward the screen

All measurements are relative to your shoulder width, so moving closer to
or further from the camera doesn't set off false alarms.


TUNING
------
Getting too many alerts, or too few? Open posture_monitor.py in a text
editor and change the THRESHOLDS numbers near the top. Larger numbers mean
it's more forgiving. The video window shows each measurement next to its
limit, so you can slouch on purpose and see which numbers react.


TIPS
----
- Place the camera at roughly eye level, facing you.
- Make sure your face and both shoulders are visible in the frame.
- Good, even lighting helps tracking.
- Recalibrate (press c) if you move your chair, desk or camera.


TROUBLESHOOTING
---------------
"command not found: pip"
    Activate the virtual environment first (see RUNNING IT), or use
    "python3 -m pip" instead of "pip".

"externally-managed-environment" error
    You're installing outside the virtual environment. Activate it first.

MediaPipe fails to install / "No matching distribution"
    Your Python version is too new. Use Python 3.12.

"Could not open camera"
    Check that camera permission is allowed, close other apps using the
    camera (Zoom, FaceTime...), or try --camera 1.

"Can't see you clearly"
    Move back until both shoulders are in view, or improve the lighting.

No notifications appear
    Check that notifications are turned on for Terminal (Mac) or for
    Python (Windows) in your system notification settings.
