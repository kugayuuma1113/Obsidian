# 第4章：PyTorch で DQN を実装する (Implementation)

この章では、深層学習フレームワーク **PyTorch** を使って、CartPole-v1を解くDQNエージェントを実装します。

## 必要なライブラリ
```bash
pip install torch gymnasium[classic_control] numpy matplotlib
```

## 実装コード
コードが少し長くなりますが、以下のパートに分かれています。
1. **ReplayBuffer**: 経験データを保存するクラス。
2. **QNetwork**: ニューラルネットワークの定義。
3. **Agent**: 行動選択と学習を行うクラス。
4. **Main Loop**: 学習を実行するメイン部分。

```python
import gymnasium as gym
import math
import random
import matplotlib.pyplot as plt
from collections import deque, namedtuple

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

# GPUが使えるなら使う
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- 1. Replay Buffer ---
Transition = namedtuple('Transition', ('state', 'action', 'next_state', 'reward', 'done'))

class ReplayBuffer:
    def __init__(self, capacity):
        self.memory = deque([], maxlen=capacity)

    def push(self, *args):
        self.memory.append(Transition(*args))

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)

# --- 2. Q-Network ---
class DQN(nn.Module):
    def __init__(self, n_observations, n_actions):
        super(DQN, self).__init__()
        self.layer1 = nn.Linear(n_observations, 128)
        self.layer2 = nn.Linear(128, 128)
        self.layer3 = nn.Linear(128, n_actions)

    def forward(self, x):
        x = F.relu(self.layer1(x))
        x = F.relu(self.layer2(x))
        return self.layer3(x)

# --- 3. Hyperparameters & Training Setup ---
BATCH_SIZE = 128
GAMMA = 0.99
EPS_START = 0.9
EPS_END = 0.05
EPS_DECAY = 1000
TAU = 0.005  # ターゲットネットワークのソフト更新係数 (Soft Update)
LR = 1e-4

env = gym.make("CartPole-v1")
n_actions = env.action_space.n
state, info = env.reset()
n_observations = len(state)

policy_net = DQN(n_observations, n_actions).to(device)
target_net = DQN(n_observations, n_actions).to(device)
target_net.load_state_dict(policy_net.state_dict()) # 初期化時は同じ重み

optimizer = optim.AdamW(policy_net.parameters(), lr=LR, amsgrad=True)
memory = ReplayBuffer(10000)

steps_done = 0

def select_action(state):
    global steps_done
    sample = random.random()
    eps_threshold = EPS_END + (EPS_START - EPS_END) * \
        math.exp(-1. * steps_done / EPS_DECAY)
    steps_done += 1
    
    if sample > eps_threshold:
        with torch.no_grad():
            return policy_net(state).max(1)[1].view(1, 1)
    else:
        return torch.tensor([[env.action_space.sample()]], device=device, dtype=torch.long)

def optimize_model():
    if len(memory) < BATCH_SIZE:
        return
    
    transitions = memory.sample(BATCH_SIZE)
    batch = Transition(*zip(*transitions))

    # バッチデータをテンソルに変換（非終端状態のマスク作成など）
    non_final_mask = torch.tensor(tuple(map(lambda s: s is not None, batch.next_state)), device=device, dtype=torch.bool)
    non_final_next_states = torch.cat([s for s in batch.next_state if s is not None])
    
    state_batch = torch.cat(batch.state)
    action_batch = torch.cat(batch.action)
    reward_batch = torch.cat(batch.reward)

    # Q(s_t, a_t) を計算
    state_action_values = policy_net(state_batch).gather(1, action_batch)

    # V(s_{t+1}) をターゲットネットワークで計算
    next_state_values = torch.zeros(BATCH_SIZE, device=device)
    with torch.no_grad():
        next_state_values[non_final_mask] = target_net(non_final_next_states).max(1)[0]
    
    # 教師データ (期待されるQ値) = r + gamma * max Q(s', a')
    expected_state_action_values = (next_state_values * GAMMA) + reward_batch

    # 損失関数の計算 (Huber Loss)
    criterion = nn.SmoothL1Loss()
    loss = criterion(state_action_values, expected_state_action_values.unsqueeze(1))

    # バックプロパゲーション
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_value_(policy_net.parameters(), 100)
    optimizer.step()

# --- 4. Main Training Loop ---
if torch.cuda.is_available():
    num_episodes = 600
else:
    num_episodes = 200 # CPUだと遅いので回数を減らす

episode_durations = []

print(f"Training on {device}...")

for i_episode in range(num_episodes):
    state, info = env.reset()
    state = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
    
    for t in range(500): # ステップ上限
        action = select_action(state)
        observation, reward, terminated, truncated, _ = env.step(action.item())
        reward = torch.tensor([reward], device=device)
        done = terminated or truncated

        if terminated:
            next_state = None
        else:
            next_state = torch.tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)

        # メモリに保存
        memory.push(state, action, next_state, reward, done)

        state = next_state

        # 学習ステップ
        optimize_model()

        # ターゲットネットワークのソフト更新
        target_net_state_dict = target_net.state_dict()
        policy_net_state_dict = policy_net.state_dict()
        for key in policy_net_state_dict:
            target_net_state_dict[key] = policy_net_state_dict[key]*TAU + target_net_state_dict[key]*(1-TAU)
        target_net.load_state_dict(target_net_state_dict)

        if done:
            episode_durations.append(t + 1)
            break

    if (i_episode + 1) % 50 == 0:
        print(f"Episode {i_episode + 1}/{num_episodes} finished. Duration: {episode_durations[-1]}")

print("Complete")
# 結果のプロット (省略可能)
# plt.plot(episode_durations)
# plt.show()
env.close()
```

### ポイント解説
- **Loss計算**: `SmoothL1Loss` (Huber Loss) を使うことで、誤差が大きい時の勾配を抑え、学習を安定させています。
- **Target Networkの更新**: ここでは `TAU` を使った「ソフト更新」を採用しています。完全に同期するより滑らかに追従します。

---

## 次のステップ
DQNは強力ですが、実装が複雑になりがちです。より高度な最新アルゴリズム（PPOなど）を手軽に使うために、既製のライブラリを使ってみましょう。

👉 **次の章へ（理論）**: [[T05_Advanced_RL]]

🔙 **前の章へ（理論）**: [[T04_DQN_Theory]]

🔙 **コースマップに戻る**: [[Course_Map]]
