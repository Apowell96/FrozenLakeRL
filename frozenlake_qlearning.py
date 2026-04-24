import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt


### Creating the enviroment (FrozenLake)
env = gym.make("FrozenLake-v1", is_slippery=False)


### Getting the obsivation and action space sizes
n_states = env.observation_space.n
n_actions = env.action_space.n

print(f"States: {n_states}, Actions: {n_actions}")

### parameters for Q-learning

alpha = 0.1          # learning rate
gamma = 0.99         # discount factor
epsilon = 1.0        # exploration rate
epsilon_min = 0.01
epsilon_decay = 0.999

episodes = 2000
max_steps = 100

q_table = np.zeros((n_states, n_actions))
episode_rewards = []

### Training the model
for episode in range(episodes):
    state, info = env.reset()
    total_reward = 0

    for step in range(max_steps):
        if np.random.rand() < epsilon:
            action = env.action_space.sample()
        else:
            action = np.argmax(q_table[state])

        next_state, reward, terminated, truncated, info = env.step(action)

        q_table[state, action] = q_table[state, action] + alpha * (
            reward + gamma * np.max(q_table[next_state]) - q_table[state, action]
        )

        state = next_state
        total_reward += reward

        if terminated or truncated:
            break

    epsilon = max(epsilon_min, epsilon * epsilon_decay)
    episode_rewards.append(total_reward)

    if (episode + 1) % 1000 == 0:
        print(
            f"Episode {episode + 1}, "
            f"average reward (last 1000): {np.mean(episode_rewards[-1000:]):.3f}, "
            f"epsilon: {epsilon:.3f}"
        )

print("\nTraining complete.")
print("Final Q-table:")
print(q_table)


### plotting the rewards
window = 100
moving_avg = np.convolve(episode_rewards, np.ones(window) / window, mode="valid")

plt.figure(figsize=(10, 5))
plt.plot(episode_rewards, alpha=0.4, label="Episode reward")
plt.plot(range(window - 1, len(episode_rewards)), moving_avg, label="100-episode moving average")
plt.xlabel("Episode")
plt.ylabel("Reward")
plt.title("FrozenLake Q-learning Training Rewards")
plt.legend()
plt.show()


### evaluating the trained model
eval_episodes = 100
successes = 0

for _ in range(eval_episodes):
    state, info = env.reset()

    for _ in range(max_steps):
        action = np.argmax(q_table[state])
        next_state, reward, terminated, truncated, info = env.step(action)
        state = next_state

        if terminated or truncated:
            if reward == 1:
                successes += 1
            break

success_rate = successes / eval_episodes
print(f"Evaluation success rate over {eval_episodes} episodes: {success_rate:.2f}")

env.close()