import time
from pynput.keyboard import Controller, Key
import cv2
import eye
import numpy as np
import gymnasium as gym
from gymnasium import spaces


BAR_BRIGHT = 80
STALL_SECONDS = 0.5
RESTART_WAIT = 1.5
RESTART_TIMEOUT = 8.0
START_PROGRESS = 0.05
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

class GeometryDashEnv(gym.Env):
    def __init__(self):
        super().__init__()
        self.observation_space = spaces.Box(
            low=0, high=255,
            shape= (eye.STACK, eye.IMAGE_SIZE, eye.IMAGE_SIZE),
            dtype=np.uint8)
        self.action_space = spaces.Discrete(2)
        self.steps = 0
        self.tick = time.time()

    def wait_for_tick(self):
        time.sleep(max(0, self.tick - time.time()))
        self.tick = max(self.tick + 1/ eye.LOOKS_PER_SECOND, time.time())

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        release_all()
        time.sleep(RESTART_WAIT)
        eye.recent_looks.clear()
        start = time.time()
        while True:
            obs,_,_ = eye.look()
            if read_progress() < START_PROGRESS:
                break
            if(time.time() - start > RESTART_TIMEOUT):
              print("WARNING: level did not restart. Start it yourself.")
              start = time.time()
            time.sleep(0.05)
        reset_death_tracking()
        self.steps = 0
        self.tick = time.time() + 1/eye.LOOKS_PER_SECOND
        return obs, {}
