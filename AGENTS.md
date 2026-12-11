# AGENTS.md

## What this is
A computer vision judge for the FTC 2025-2026 DECODE season, built for the Nomadic Dragons team. It reads a camera or video feed, detects purple and green balls by HSV color, finds baskets with ArUco markers, tracks balls between frames and counts scoring entries during a timed match (AUTO, transition, TELEOP).

## Layout
- `main.py` everything: `BallTracker` (centroid tracking) and `FTCDecodeJudge` (detection, scoring, match state, drawing, keyboard loop). The module docstring calls this "CV Judge v5".
- `README.md` overview, scoring table and key controls.

## Setup and run
```bash
pip install opencv-python opencv-contrib-python numpy
python main.py            # camera index 0
python main.py 1          # another camera index
python main.py match.mp4  # a video file (loops when it ends)
```
It opens OpenCV windows, so it needs a display and a camera or video. On `q` it writes a `match_<timestamp>.json` report in the current directory.

## Checks
There are no tests. An offline syntax check that needs no install:
```bash
python3 -m py_compile main.py
```

## Conventions
- Tuning knobs (`min_ball_area`, `min_circularity`, `basket_radius`, `frame_skip`, `process_width`, `roi_y_top`, `roi_y_bot`) are attributes on `FTCDecodeJudge`; the `__main__` block lists them.
- Keyboard controls are defined in `FTCDecodeJudge.run()`. The README key table and the Claude validation section describe an older version (for example, `1`/`2` now set basket positions, not the MOTIF). Treat `main.py` as the source of truth and update the README when you change controls.
- Keep scoring values aligned with the official DECODE Competition Manual.

## Do not
- Do not commit generated `match_*.json` reports or recorded videos.
- Do not add API keys to the code; read any key from the environment.
- The code is "All rights reserved" (see README license); do not add an open source license.
