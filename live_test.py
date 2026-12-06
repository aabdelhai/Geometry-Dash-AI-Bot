import time
import game
import eye
import numpy as np
def read_now():
    eye.look()
    return game.read_progress()

def test_empty_bar_at_start():
    print("TEST 1: start the level, then press Esc to pause it (bar at ~0%).")
    eye.start_game()
    readings = [read_now() for _ in range(10)]
    print("readings:", [round(r, 3) for r in readings])
    assert max(readings) < 0.02, f"bar should be empty, but max reading was {max(readings):.3f}"
    print("TEST 1 PASSED")

def test_bar_grows_while_alive():
    print("TEST 2: play and stay alive for 8 seconds.")
    eye.start_game()
    readings = []
    start = time.time()
    while time.time() - start < 8:
        readings.append(read_now())
        time.sleep(0.25)
    print("DONE. Compare the last reading to the game's % now.")
    print("readings:", [round(r, 3) for r in readings])

    assert readings[-1] > readings[0], "the bar never grew"
    drops = [i for i in range(1, len(readings)) if readings[i] < readings[i - 1] - 0.01]
    assert not drops, f"the bar went backwards at readings {drops}"
    print(f"TEST 2 PASSED. Grew from {readings[0]:.3f} to {readings[-1]:.3f}")

def test_death_detection():
    print("TEST 3: start the level DURING the countdown, play a few seconds, then crash on purpose.")
    game.reset_death_tracking()
    eye.start_game()

    started = False          # don't judge anything until the bar has moved at least once
    alive_max_stall = 0      # longest normal pause while alive
    last_move_look = 0       # which look the bar last moved on
    detected_look = None
    looks = 0
    next_look = time.time()
    deadline = time.time() + 40

    while time.time() < deadline:
        time.sleep(max(0, next_look - time.time()))     # keep a steady 30 looks per second
        next_look += 1 / eye.LOOKS_PER_SECOND

        looks += 1
        progress = read_now()
        if not started:
            started = progress > 0
            if not started:
                continue

        prev_stall = game.stall_steps
        dead = game.check_death(progress)
        if game.stall_steps == 0:                       # the bar moved on this look
            alive_max_stall = max(alive_max_stall, prev_stall)
            last_move_look = looks

        if game.stall_steps >= 5 or looks % 30 == 0:
            print(f"look {looks:4d}  progress {progress:.3f}  stalled {game.stall_steps:2d}  dead={dead}")
        if dead:
            detected_look = looks
            break

    assert detected_look is not None, "death was never detected (did you crash?)"
    delay = detected_look - last_move_look
    print(f"longest pause while alive: {alive_max_stall} looks")
    print(f"detected {delay} looks after the bar's last move (stall_limit = {game.stall_limit})")
    assert alive_max_stall < game.stall_limit // 2, "normal pauses are too close to the death limit"
    assert delay == game.stall_limit, "death was detected at the wrong time"
    print("TEST 3 PASSED")

def test_reset():
    print("TEST 4: start the level during the countdown, then don't touch anything.")
    eye.start_game()
    env = game.GeometryDashEnv()
    for attempt in range(3):
        t0 = time.time()
        obs, info = env.reset()
        print(f"attempt {attempt + 1}: reset took {time.time() - t0:.1f}s, "
              f"shape {obs.shape}, dtype {obs.dtype}, progress {game.read_progress():.3f}")
        assert obs.shape == (4, 84, 84)
        assert obs.dtype == np.uint8

        deadline = time.time() + 30
        while time.time() < deadline:                      # no input: the cube hits the first spike
            time.sleep(1 / eye.LOOKS_PER_SECOND)
            eye.look()
            if game.check_death(game.read_progress()):
                print("   crashed, resetting...")
                break
        else:
            print("   no crash detected in 30 s")
    game.release_all()
    print("TEST 4 PASSED")

def test_step():
    print("TEST 5: start the level during the countdown. A simple bot taps every second.")
    eye.start_game()
    env = game.GeometryDashEnv()
    try:
        for attempt in range(10):
            obs, _ = env.reset()
            total = 0.0
            t0 = time.time()
            while True:
                action = 1 if env.steps % 30 < 5 else 0  # hold 5 ticks, release 25
                obs, reward, terminated, truncated, info = env.step(action)
                total += reward
                if terminated or truncated:
                    break
            elapsed = time.time() - t0
            fps = env.steps / elapsed
            print(f"attempt {attempt + 1}: {env.steps} steps, {fps:.0f} fps, "
                  f"reward {total:.2f}, max progress {info['max_progress']:.3f}, "
                  f"died={info.get('died', False)}, lookback={info.get('lookback')}")
            assert obs.shape == (4, 84, 84)
            assert terminated, "attempt ended without a death or win (timeout?)"
            assert fps > 25, f"loop is too slow ({fps:.0f} fps)"
    finally:
        env.close()
    print("TEST 5 PASSED")
if __name__ == "__main__":
    # test_empty_bar_at_start()
    # test_bar_grows_while_alive()
    # test_death_detection()
    # test_reset()
    test_step()