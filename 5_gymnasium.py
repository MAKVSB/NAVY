import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque
import matplotlib.pyplot as plt
import time

# Nastavení device: Z nějakého důvodu je CUDA na mém stroji daleko pomalejší než cpu a to mám 3070 xDDD
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
device = torch.device("cpu")

# Neural Network (supervised by Q-learning)
class QNet(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(QNet, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
        )

    def forward(self, x):
        return self.fc(x)


# Hyperparametry
env = gym.make("CartPole-v1", render_mode=None)
state_dim = env.observation_space.shape[0]
action_dim = env.action_space.n
lr = 0.001
gamma = 0.99
epsilon = 1.0
epsilon_decay = 0.995
min_epsilon = 0.01
episodes = 500
batch_size = 64
memory = deque(maxlen=10000)

# Vytvoření modelu a optimizátoru
model = QNet(state_dim, action_dim).to(device)
optimizer = optim.Adam(model.parameters(), lr=lr)
loss_fn = nn.MSELoss()


# Trénování (a přehrání)
def train():
    if len(memory) < batch_size:
        return

    batch = random.sample(memory, batch_size)
    states, actions, rewards, next_states, dones = zip(*batch)

    states = torch.FloatTensor(np.array(states)).to(device)
    next_states = torch.FloatTensor(np.array(next_states)).to(device)
    actions = torch.LongTensor(actions).to(device)
    rewards = torch.FloatTensor(rewards).to(device)
    dones = torch.FloatTensor(dones).to(device)

    q_values = model(states)
    next_q_values = model(next_states)

    q_targets = q_values.clone()
    for i in range(batch_size):
        q_targets[i, actions[i]] = rewards[i] + gamma * torch.max(next_q_values[i]) * (
            1 - dones[i]
        )

    loss = loss_fn(q_values, q_targets)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


# Trénovací cyklus
rewards_per_episode = []

for ep in range(episodes):
    state = env.reset()[0]
    total_reward = 0

    for t in range(500):
        if random.random() < epsilon:
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
                q_vals = model(state_tensor)
                action = torch.argmax(q_vals).item()

        next_state, reward, done, _, _ = env.step(action)
        memory.append((state, action, reward, next_state, done))
        train()

        state = next_state
        total_reward += reward
        if done:
            break

    rewards_per_episode.append(total_reward)
    epsilon = max(min_epsilon, epsilon * epsilon_decay)
    if (ep + 1) % 10 == 0:
        print(f"Episode {ep + 1}, Reward: {total_reward}")

# Vykreslení posledního pokusu:
plt.plot(rewards_per_episode)
plt.xlabel("Episode")
plt.ylabel("Reward")
plt.title("Training Progress")
plt.show()

# Vizualizační model
eval_env = gym.make("CartPole-v1", render_mode="human")
state = eval_env.reset()[0]
done = False
total_reward = 0

while not done:
    eval_env.render()
    time.sleep(0.02)  # Zpomalení animace

    state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
    with torch.no_grad():
        action = torch.argmax(model(state_tensor)).item()

    state, reward, done, _, _ = eval_env.step(action)
    total_reward += reward

print("Final test reward:", total_reward)
eval_env.close()
