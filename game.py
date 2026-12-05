import time
from pynput.keyboard import Controller, Key
import cv2
import eye

BAR_BRIGHT = 80
STALL_SECONDS = 0.5
stall_limit = int(STALL_SECONDS * eye.LOOKS_PER_SECOND)
last_progress = 0.0
stall_steps = 0
keyboard = Controller()
holding = False

def read_progress():
    gray = cv2.cvtColor(eye.latest_bar, cv2.COLOR_BGRA2GRAY)
    cols = gray.mean(axis=0)
    filled = cols > BAR_BRIGHT
    return float(filled.mean())
def check_death(progress):
    global last_progress, stall_steps

    if progress != last_progress:
        stall_steps = 0
    else:
        stall_steps += 1
    last_progress = progress
    return stall_steps >= stall_limit

def reset_death_tracking():
    global last_progress, stall_steps
    last_progress = 0.0
    stall_steps = 0

def set_hold(hold):
    global holding
    if hold and not holding:
        keyboard.press(Key.space)
        holding = True
    elif hold and holding:
        keyboard.release(Key.space)
        holding = False

def release_all():
    set_hold(False)
