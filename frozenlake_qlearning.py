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

alpha = 0.8          # learning rate
gamma = 0.95         # discount factor
epsilon = 1.0        # exploration rate
epsilon_min = 0.05
epsilon_decay = 0.995

episodes = 2000
max_steps = 100

q_table = np.zeros((n_states, n_actions))
episode_rewards = []

### Training the model
for episode in range(episodes):
    state, info = env.reset()
    total_reward = 0

    for step in range(max_steps):
        
        ### Greedy action selection with epsilon exploration
        
        if np.random.rand() < epsilon:
            action = env.action_space.sample()
        else:
            action = np.argmax(q_table[state])

        next_state, reward, terminated, truncated, info = env.step(action)

        ### updating the Q-table using the Q-learning formula
        best_next_action = np.argmax(q_table[next_state])
        q_table[state, action] = q_table[state, action] + alpha * (
            reward + gamma * q_table[next_state, best_next_action] - q_table[state, action]
        )

        state = next_state
        total_reward += reward

        if terminated or truncated:
            break

    epsilon = max(epsilon_min, epsilon * epsilon_decay)
    episode_rewards.append(total_reward)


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

for episode in range(eval_episodes):
    state, info = env.reset()

    for step in range(max_steps):
        action = np.argmax(q_table[state])
        next_state, reward, terminated, truncated, info = env.step(action)
        state = next_state

        if terminated or truncated:
            successes += reward
            break

success_rate = successes / eval_episodes
print(f"\nEvaluation success rate over {eval_episodes} episodes: {success_rate:.2f}")

env.close()