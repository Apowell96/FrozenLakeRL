import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import time

from IPython.display import display, clear_output

#### Creating the enviroment (CartPole)
env = gym.make("CartPole-v1", render_mode="rgb_array")

print("Observation space:", env.observation_space)
print("Action space:", env.action_space)

### Visualize the environment with a random agent
state, info = env.reset()

for step in range(100):
    action = env.action_space.sample()
    state, reward, terminated, truncated, info = env.step(action)

    frame = env.render()

    plt.figure(figsize=(6, 4))
    plt.imshow(frame)
    plt.axis("off")
    plt.title(f"Random Agent - Step {step}")

    clear_output(wait=True)
    display(plt.gcf())
    plt.close()

    time.sleep(0.05)

    if terminated or truncated:
        break

print("Random run finished.")

### Discretization of the state space
num_bins = 10

bins = [
    np.linspace(-4.8, 4.8, num_bins),      # cart position
    np.linspace(-4, 4, num_bins),          # cart velocity
    np.linspace(-0.418, 0.418, num_bins),  # pole angle
    np.linspace(-4, 4, num_bins)           # pole angular velocity
]

def discretise_state(state):
    state_index = []

    for i in range(len(state)):
        index = np.digitize(state[i], bins[i])
        index = min(max(index, 0), num_bins)
        state_index.append(index)

    return tuple(state_index)

### q-table initialization
q_table = np.zeros((num_bins + 1, num_bins + 1, num_bins + 1, num_bins + 1, env.action_space.n))

alpha = 0.1
gamma = 0.99

epsilon = 1.0
epsilon_min = 0.05
epsilon_decay = 0.995

episodes = 1500
max_steps = 500

episode_rewards = []

### Training the model
for episode in range(episodes):
    state, info = env.reset()
    discrete_state = discretise_state(state)

    total_reward = 0

    for step in range(max_steps):
        if np.random.random() < epsilon:
            action = env.action_space.sample()
        else:
            action = np.argmax(q_table[discrete_state])

        next_state, reward, terminated, truncated, info = env.step(action)
        next_discrete_state = discretise_state(next_state)

        best_next_action = np.max(q_table[next_discrete_state])

        q_table[discrete_state + (action,)] = q_table[discrete_state + (action,)] + alpha * (
            reward + gamma * best_next_action - q_table[discrete_state + (action,)]
        )

        discrete_state = next_discrete_state
        total_reward += reward

        if terminated or truncated:
            break

    epsilon = max(epsilon_min, epsilon * epsilon_decay)
    episode_rewards.append(total_reward)

    if (episode + 1) % 100 == 0:
        avg_reward = np.mean(episode_rewards[-100:])
        print(f"Episode {episode + 1}, Average Reward: {avg_reward:.2f}, Epsilon: {epsilon:.3f}")

print("Training complete.")

#### vusualize the training progress
plt.figure(figsize=(10, 5))
plt.plot(episode_rewards, label="Episode Reward")

window = 50
moving_average = np.convolve(episode_rewards, np.ones(window) / window, mode="valid")

plt.plot(range(window - 1, len(episode_rewards)), moving_average, label="50 Episode Moving Average")

plt.xlabel("Episode")
plt.ylabel("Reward")
plt.title("CartPole Q-learning Training Progress")
plt.legend()
plt.show()

### vusualize the trained agent
state, info = env.reset()
discrete_state = discretise_state(state)

total_reward = 0

for step in range(500):
    action = np.argmax(q_table[discrete_state])

    state, reward, terminated, truncated, info = env.step(action)
    discrete_state = discretise_state(state)

    total_reward += reward

    frame = env.render()

    plt.figure(figsize=(6, 4))
    plt.imshow(frame)
    plt.axis("off")
    plt.title(f"Trained Agent - Step {step} | Reward: {total_reward}")

    clear_output(wait=True)
    display(plt.gcf())
    plt.close()

    time.sleep(0.03)

    if terminated or truncated:
        break

print(f"Finished. Total reward: {total_reward}")


### evaluate the trained model
eval_episodes = 20
scores = []

for episode in range(eval_episodes):
    state, info = env.reset()
    discrete_state = discretise_state(state)

    total_reward = 0

    for step in range(500):
        action = np.argmax(q_table[discrete_state])

        state, reward, terminated, truncated, info = env.step(action)
        discrete_state = discretise_state(state)

        total_reward += reward

        if terminated or truncated:
            break

    scores.append(total_reward)

print("Evaluation scores:", scores)
print("Average score:", np.mean(scores))