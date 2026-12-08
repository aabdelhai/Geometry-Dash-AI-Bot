import csv
import os
import time

import eye
from dqn_agent import DQNAgent
from game import GeometryDashEnv, DEATH_PENALTY

CHECKPOINT = "dqn_checkpoint.pt"
BEST = "best_model.pt"
LOG = "traning_log.csv"
MAX_ATTEMPTS = 5000
SAVE_EVERY = 10

def main():
    env = GeometryDashEnv()
    agent = DQNAgent(n_actions=env.action_space.n)
    if os.path.exists(CHECKPOINT):
        agent.load(CHECKPOINT)
        print(f"Resumed from {CHECKPOINT} at step {agent.steps}, epsilon {agent.epsilon():.2f} ")

    log_file = open(LOG, "a", newline="")
    log = csv.writer(log_file)
    if os.path.getsize(LOG) == 0:
        log.writerow(["attempt", "seconds", "reward", "max_progress", "epsilon", "loss", "steps"])

    eye.start_game()
    best = 0.0
    try:
        for attempt in range(MAX_ATTEMPTS + 1):
         obs, _ = env.reset()
         total = 0.0
         t0 = time.time()
         ticks = 0
         while True:
             action = agent.act(obs)
             next_obs, reward, terminated,truncated,info  = env.step(action)
             agent.remember(obs, action, reward, next_obs, terminated)
             if info.get("died"):
                 agent.buffer.apply_death(info["lookback"], DEATH_PENALTY)
             total += reward
             agent.learn_step()
             obs = next_obs
             ticks += 1
             if terminated or truncated:
                 break
         seconds = info["seconds"]
         if info.get("died"):
             seconds -= info["lookback"]/ eye.LOOKS_PER_SECOND
         fps = ticks / (time.time() - t0)
         log.writerow([attempt, f"{seconds:.2f}", f"{total:.2f}", f"{info['max_progress']:.3f}",
                          f"{agent.epsilon():.3f}", agent.last_loss, agent.steps])
         log_file.flush()
         print(f"Attempt {attempt}: {seconds:.1f}s alive, progress {info['max_progress']:.1%}, "
               f"reward {total:.2f}, epsilon {agent.epsilon():.2f}, {fps:.0f} fps")
         if seconds > best:
             best = seconds
             agent.save(BEST)
         if attempt % SAVE_EVERY == 0:
             agent.save(CHECKPOINT)
    except KeyboardInterrupt:
        print("Stopped")
    finally:
        env.close()
        agent.save(CHECKPOINT)
        log_file.close()


if __name__ == "__main__":
    main()
