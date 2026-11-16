import random
import time

from pynput.keyboard import Controller, Key


INTERVAL = 1.0        # every(): seconds between jumps
JUMP_CHANCE = 0.1     # the probability (used in ar_random() func)
RUN_SECONDS = 30      # how the script runs

keyboard = Controller()

# jump function
def jump():
    keyboard.press(Key.space)
    time.sleep(0.05)
    keyboard.release(Key.space)

# Countirng down 5
def start_game():
    for i in range(5, 0, -1):
        print(f"Starting in {i}... switch to Geometry Dash!")
        time.sleep(1)
    print("Go!")

# jump steadily on every interval
def every():
    start = time.time()
    jumps = 0
    while time.time() - start < RUN_SECONDS:
        jump()
        jumps += 1
        print(f"Jump {jumps}")
        time.sleep(INTERVAL)
    return jumps


# random jump
def at_random():
    start = time.time()
    jumps = 0
    while time.time() - start < RUN_SECONDS:
        if random.random() < JUMP_CHANCE:
            jump()
            jumps += 1
            print(f"Jump {jumps}")
        time.sleep(0.1)
    return jumps


def main():
    start_game()
    try:
        # pick either mode
        jumps = every()
        # jumps = at_random()

        print(f"Done. {jumps} jumps.")
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        keyboard.release(Key.space) 


if __name__ == "__main__":
    main()