import time

import game


def test_hold_in_text_editor():
    print("Click into an empty text file or notes app. You have 5 seconds.")
    for i in range(5, 0, -1):
        print(f"Starting in {i}")
        time.sleep(1)

    try:
        print("holding for 2 seconds...")
        game.set_hold(True)
        game.set_hold(True)         # calling it again should do nothing new
        time.sleep(2)
        game.set_hold(False)
        print("released")
    finally:
        game.release_all()

def test_tap_vs_hold_in_game():
    print("Start Stereo Madness and unpause during the countdown.")
    for i in range(5, 0, -1):
        print(f"Starting in {i}")
        time.sleep(1)

    try:
        print("TAP (0.05 s)")
        game.set_hold(True)
        time.sleep(0.05)
        game.set_hold(False)
        time.sleep(1.5)

        print("HOLD (2 s)")
        game.set_hold(True)
        time.sleep(2)
        game.set_hold(False)
    finally:
        game.release_all()

if __name__ == "__main__":
    # test_hold_in_text_editor()
    # test_tap_vs_hold_in_game()