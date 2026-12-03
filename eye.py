"""
THE EYE: what the AI sees.

Each "look" does 6 steps:
    1. ONE screenshot: VIEW box + progress bar (mss)
    2. Grayscale: remove color               (OpenCV)
    3. Shrink to 168 x 168 FIRST             (OpenCV, makes step 4 much faster)
    4. Edges: keep only strong outlines      (OpenCV Sobel + threshold)
    5. Shrink to 84 x 84, then brighten      (OpenCV)
    6. Stack the last 4 looks                (so the AI can see motion)

How to use:
    1. Open Geometry Dash and start Stereo Madness.
    2. Run:  python eye.py
    3. Switch to the game during the 5-second countdown and play normally.
    4. Open the eye_frames folder to see what the AI saw.

This file does NOT press any keys. It only watches.
"""

import os
import time
from collections import deque

import cv2
import mss
import numpy as np

# ---------- Settings (change these) ----------
VIEW = {"left": 370, "top": 300, "width": 880, "height": 360}  # the box the AI looks at
BAR = {"left": 432, "top": 19, "width": 556, "height": 3}      # thin box INSIDE the progress bar (game.py reads it)
IMAGE_SIZE = 84          # final picture is 84 x 84 (standard DQN size)
EDGE_SIZE = 168          # find edges on a 168 x 168 copy (2x final size) instead of the full screenshot
EDGE_CUTOFF = 60         # edges this faint or fainter become black (removes background squares)
EDGE_BOOST = 2           # how much to brighten the edges after shrinking (was 4 before shrink-first)
STACK = 4                # how many recent looks the AI gets at once
LOOKS_PER_SECOND = 30    # how many screenshots per second
RUN_SECONDS = 10         # how long the test runs
SAVE_EVERY = 15          # save a picture every 15 looks (about twice a second)
SAVE_FOLDER = "eye_frames"
# ---------------------------------------------

# Source: python-mss docs, OpenCV/NumPy example
# https://python-mss.readthedocs.io/stable/examples.html
#     with mss.MSS() as sct:
#         img = np.array(sct.grab(monitor))
# one camera and reuse it everytime.
camera = mss.MSS()

# ONE screenshot box that covers both VIEW and BAR (Dec 3 speed fix).
# On a Mac every screenshot costs ~20 ms even if it is tiny (our 3-pixel-tall bar
# screenshot also took ~20 ms). So 1 bigger screenshot is cheaper than 2 small ones.
BOTH = {"left": min(VIEW["left"], BAR["left"]),
        "top": min(VIEW["top"], BAR["top"])}
BOTH["width"] = max(VIEW["left"] + VIEW["width"], BAR["left"] + BAR["width"]) - BOTH["left"]
BOTH["height"] = max(VIEW["top"] + VIEW["height"], BAR["top"] + BAR["height"]) - BOTH["top"]

latest_bar = None   # the progress-bar strip from the newest screenshot (game.py reads it)

# Holds the last 4 looks. When a 5th comes in, the oldest drops out.
# (Gymnasium does the same job with its FrameStackObservation wrapper:
#  https://gymnasium.farama.org/api/wrappers/observation_wrappers/ )
recent_looks = deque(maxlen=STACK)

# How long the last look took, in milliseconds (game.py reads this to find the slow part).
# Source: Python docs, time.perf_counter
# https://docs.python.org/3/library/time.html#time.perf_counter
#     "a clock with the highest available resolution to measure a short duration"
timing = {"screenshot_ms": 0.0, "processing_ms": 0.0}


def cut_out(shot, box):
    """Cut one box out of the big BOTH screenshot (NumPy slicing: rows, then columns)."""
    top, left = box["top"] - BOTH["top"], box["left"] - BOTH["left"]
    return shot[top:top + box["height"], left:left + box["width"]]


def grab_screen():
    """1. ONE screenshot covering VIEW and BAR, then cut into the two pieces.
    Comes back as Blue-Green-Red-Alpha. Saves the bar piece in latest_bar."""
    global latest_bar
    shot = np.array(camera.grab(BOTH))
    latest_bar = cut_out(shot, BAR)
    return cut_out(shot, VIEW)


def to_grayscale(picture):
    """2. remove color.

    Source: Stable-Baselines3 WarpFrame (the standard DQN preprocessing)
    https://stable-baselines3.readthedocs.io/en/master/_modules/stable_baselines3/common/atari_wrappers.html
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    We use COLOR_BGRA2GRAY because mss gives Blue-Green-Red-Alpha.
    """
    return cv2.cvtColor(picture, cv2.COLOR_BGRA2GRAY)


def find_edges(gray):
    """3: keep only outlines, so changing background colors don't matter.

    Source: OpenCV Sobel tutorial ("a simple Edge Detector")
    https://docs.opencv.org/4.x/d2/d2c/tutorial_sobel_derivatives.html
        Sobel(src_gray, grad_x, ddepth, 1, 0, ksize, scale, delta, BORDER_DEFAULT);
        Sobel(src_gray, grad_y, ddepth, 0, 1, ksize, scale, delta, BORDER_DEFAULT);
        convertScaleAbs(grad_x, abs_grad_x);
        convertScaleAbs(grad_y, abs_grad_y);
        addWeighted(abs_grad_x, 0.5, abs_grad_y, 0.5, 0, grad);
    (That's the C++ version; below is the same thing in Python.)

    Why edges: DashVMC, a 2026 Geometry Dash AI, does the same:
    "converted to grayscale, passed through Sobel edge detection, and resized"
    https://github.com/Tariolle/dash-vmc
    """
    grad_x = cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3)   # left-right changes
    grad_y = cv2.Sobel(gray, cv2.CV_16S, 0, 1, ksize=3)   # up-down changes
    abs_grad_x = cv2.convertScaleAbs(grad_x)
    abs_grad_y = cv2.convertScaleAbs(grad_y)
    return cv2.addWeighted(abs_grad_x, 0.5, abs_grad_y, 0.5, 0)


def remove_weak_edges(edges):
    """3b: throw away faint edges (the background squares), keep strong
    ones (spikes, blocks, player, ground). Faint = EDGE_CUTOFF or below -> black.

    We measured this on real screenshots: background-square edges were at most
    ~46 brightness, spikes/player/ground were 128-255. So a cutoff of 60 sits
    safely between them. Re-checked after the shrink-first change (Dec 3):
    60 still removes the squares; 20-30 brings them back.

    Source: OpenCV thresholding tutorial, "Threshold to Zero"
    https://docs.opencv.org/4.x/db/d8e/tutorial_threshold.html
        dst(x,y) = src(x,y)  if src(x,y) > thresh
                   0         otherwise
    """
    _, strong = cv2.threshold(edges, EDGE_CUTOFF, 255, cv2.THRESH_TOZERO)
    return strong


def shrink(picture, size=IMAGE_SIZE):
    """3 and 5. shrink to size x size (168 before edges, 84 at the end).

    Source: Stable-Baselines3 WarpFrame
    https://stable-baselines3.readthedocs.io/en/master/_modules/stable_baselines3/common/atari_wrappers.html
        frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
    Source: OpenCV resize docs, why INTER_AREA
    https://docs.opencv.org/4.x/da/d54/group__imgproc__transform.html
        "To shrink an image, it will generally look best with INTER_AREA interpolation"

    Why shrink BEFORE edges (our own change, Dec 3): the screenshot is 880 x 360
    (about 317,000 pixels; mss takes Mac screenshots at normal size, not Retina 2x).
    On a 168 x 168 copy it is about 28,000 pixels, so edges are faster, and the
    final picture looks the same.
    """
    return cv2.resize(picture, (size, size), interpolation=cv2.INTER_AREA)


def brighten(picture):
    """4b. shrinking makes the thin edge lines faint, so we brighten them.
    Anything that goes over 255 just stays 255 (pure white).

    Source: OpenCV docs for convertScaleAbs (same function the Sobel tutorial uses)
    https://docs.opencv.org/4.x/d2/de8/group__core__array.html
        dst(I) = saturate_cast<uchar>(|src(I) * alpha + beta|)
    """
    return cv2.convertScaleAbs(picture, alpha=EDGE_BOOST)


def see():
    """Steps 1-5: one cleaned-up 84 x 84 picture. Also returns the in-between
    steps so we can save them and check them."""
    start = time.perf_counter()
    color = grab_screen()
    screenshot_done = time.perf_counter()
    gray = to_grayscale(color)
    medium = shrink(gray, EDGE_SIZE)                 # NEW: shrink first (fast)
    edges = remove_weak_edges(find_edges(medium))
    small = brighten(shrink(edges))
    end = time.perf_counter()
    timing["screenshot_ms"] = (screenshot_done - start) * 1000
    timing["processing_ms"] = (end - screenshot_done) * 1000
    return small, gray, edges


def look():
    """6. add the newest picture and return the last 4 stacked.
    Shape: (4, 84, 84). This is exactly what the brain (DQN) will get later."""
    small, gray, edges = see()
    if not recent_looks:                    # very first look: fill all 4 slots
        for _ in range(STACK):
            recent_looks.append(small)
    else:
        recent_looks.append(small)
    return np.stack(recent_looks), gray, edges


def save_check_picture(number, gray, edges, small, folder=SAVE_FOLDER):
    """Save one picture with 3 panels side by side:
    grayscale | edges | final 84x84 (what the AI really gets)."""
    os.makedirs(folder, exist_ok=True)
    panel = (336, 336)
    row = np.hstack([
        cv2.resize(gray, panel),
        cv2.resize(edges, panel),
        cv2.resize(small, panel, interpolation=cv2.INTER_NEAREST),
    ])
    cv2.imwrite(os.path.join(folder, f"look_{number:04d}.png"), row)


def start_game():
    """Count down to Geometry Dash"""
    for i in range(5, 0, -1):
        print(f"Starting in {i}")
        time.sleep(1)
    print("Watching the game right now...")


def main():
    os.makedirs(SAVE_FOLDER, exist_ok=True)
    start_game()
    start = time.time()
    next_look = start
    looks = 0
    screenshot_total, processing_total = 0.0, 0.0
    try:
        while time.time() - start < RUN_SECONDS:
            stacked, gray, edges = look()
            looks += 1
            screenshot_total += timing["screenshot_ms"]
            processing_total += timing["processing_ms"]
            if looks % SAVE_EVERY == 0:
                save_check_picture(looks, gray, edges, stacked[-1])
            # wait only the time that's left, so we keep a steady 30 per second
            next_look += 1 / LOOKS_PER_SECOND
            time.sleep(max(0, next_look - time.time()))
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        seconds = time.time() - start
        print(f"Done. {looks} looks in {seconds:.1f} s ({looks / seconds:.0f} per second).")
        if looks:
            print(f"Each look took: screenshot {screenshot_total / looks:.1f} ms, "
                  f"processing {processing_total / looks:.1f} ms  (30 per second needs under 33 ms total)")


if __name__ == "__main__":
    main()
