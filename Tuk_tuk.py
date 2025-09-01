import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import time

# -------------------
# Training
# -------------------
# Use ansi mode for ASCII rendering
env = gym.make("Taxi-v3", render_mode="ansi")

state_size = env.observation_space.n
action_size = env.action_space.n

Q = np.zeros((state_size, action_size))

alpha = 0.1
gamma = 0.99
epsilon = 1.0
epsilon_decay = 0.999
min_epsilon = 0.05
episodes = 5000
max_steps = 200

rewards = []

for ep in range(episodes):
    state, info = env.reset()
    total_reward = 0
    terminated, truncated = False, False

    for t in range(max_steps):
        if np.random.rand() < epsilon:
            action = env.action_space.sample()
        else:
            action = np.argmax(Q[state])

        next_state, reward, terminated, truncated, info = env.step(action)

        best_next_q = np.max(Q[next_state])
        td_target = reward + gamma * best_next_q * (not terminated)
        td_error = td_target - Q[state, action]
        Q[state, action] += alpha * td_error

        state = next_state
        total_reward += reward

        if terminated or truncated:
            break

    epsilon = max(min_epsilon, epsilon * epsilon_decay)
    rewards.append(total_reward)

# Save Q-table
np.save("taxi_qtable.npy", Q)
print("💾 Q-table saved to taxi_qtable.npy")

# -------------------
# Evaluation (100 episodes)
# -------------------
print("\nEvaluating trained agent...")

eval_episodes = 100
steps_list = []
success_count = 0

for ep in range(eval_episodes):
    state, info = env.reset()
    terminated, truncated = False, False
    steps = 0

    while not (terminated or truncated) and steps < max_steps:
        action = np.argmax(Q[state])  # greedy
        state, reward, terminated, truncated, info = env.step(action)
        steps += 1

    steps_list.append(steps)
    if terminated:
        success_count += 1

avg_steps = np.mean(steps_list)
success_rate = (success_count / eval_episodes) * 100

print(f"\n📊 Evaluation over {eval_episodes} episodes")
print(f"✅ Success rate: {success_rate:.2f}%")
print(f"📉 Average steps per episode: {avg_steps:.2f}")

# -------------------
# Plot Moving Average Rewards
# -------------------
window = 100
moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')

plt.figure()
plt.plot(moving_avg)
plt.xlabel('Episode')
plt.ylabel(f"Avg reward (last {window})")
plt.title("Taxi-v3 Q-learning Training Progress")
plt.show()

# -------------------
# Visualize Taxi Agent
# -------------------
def watch_agent(episodes=3, delay=0.5):
    """Run a few episodes with rendering to visualize the trained agent"""
    for ep in range(episodes):
        state, info = env.reset()
        terminated, truncated = False, False
        steps = 0
        print(f"\n🎬 Episode {ep+1} starting...\n")
        time.sleep(1)

        while not (terminated or truncated) and steps < max_steps:
            action = np.argmax(Q[state])
            state, reward, terminated, truncated, info = env.step(action)
            
            grid = env.render()  # returns ASCII grid
            print(grid)          # now shows taxi world correctly
            
            time.sleep(delay)
            steps += 1

        print(f"✅ Episode {ep+1} finished in {steps} steps")

# Run animation for 3 episodes
watch_agent(episodes=3, delay=0.5)
