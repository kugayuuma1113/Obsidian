# 第3章：FrozenLake で Q学習エージェントを育てる (Implementation)

この章では、Gymnasium の「FrozenLake-v1」環境を使って、Q学習エージェントを実際に実装します。

## 1. 環境の確認: FrozenLake
氷の上を歩いてゴールを目指すゲームです。一部の床は穴になっており、落ちると失敗です。
- **S**: スタート
- **G**: ゴール (+1)
- **F**: 凍った床 (安全)
- **H**: 穴 (失敗)

床が滑りやすく、意図した方向に進めるとは限らない（確率的遷移）のが特徴です。

## 2. Q学習の実装

理論編で学んだ更新式をそのままコードに落とし込みます。

$$
Q(s, a) \leftarrow Q(s, a) + \alpha \left( r + \gamma \max_{a'} Q(s', a') - Q(s, a) \right)
$$

```python
import gymnasium as gym
import numpy as np
import random

# 1. 環境の準備
# is_slippery=True (デフォルト) だと滑って確率的に移動する
env = gym.make("FrozenLake-v1", is_slippery=True, render_mode=None)

# 2. Qテーブルの初期化
# 行: 状態数 (16), 列: 行動数 (4: 上下左右)
state_size = env.observation_space.n
action_size = env.action_space.n
qparam = np.zeros((state_size, action_size))

# 3. ハイパーパラメータ
total_episodes = 2000     # 学習するエピソード数
learning_rate = 0.8       # 学習率 (alpha)
gamma = 0.95              # 割引率
epsilon = 1.0             # 探索率 (初期値)
max_epsilon = 1.0
min_epsilon = 0.01
decay_rate = 0.005        # 探索率の減衰速度

# 4. 学習ループ
rewards = []

for episode in range(total_episodes):
    state, info = env.reset()
    total_reward = 0
    done = False
    
    while not done:
        # --- 行動選択 (Epsilon-Greedy) ---
        exp_tradeoff = random.uniform(0, 1)
        
        if exp_tradeoff > epsilon:
            # 活用: 最大のQ値を持つ行動
            # np.argmax だと最大値が複数ある時に偏るので、ランダム性を持たせても良い
            action = np.argmax(qparam[state, :])
        else:
            # 探索: ランダムに行動
            action = env.action_space.sample()
            
        # --- 行動実行 ---
        # FrozenLakeの行動: 0:Left, 1:Down, 2:Right, 3:Up
        new_state, reward, terminated, truncated, info = env.step(action)
        
        # 穴に落ちた(terminated=True, reward=0)ら、罰を与える工夫も可能だが、
        # ここでは標準の報酬（ゴール=1, その他=0）のみ使う
        
        # --- Q値の更新 (ここが核心) ---
        # Q(s, a) = Q(s, a) + lr * [R + gamma * max Q(s', a') - Q(s, a)]
        qparam[state, action] = qparam[state, action] + learning_rate * (
            reward + gamma * np.max(qparam[new_state, :]) - qparam[state, action]
        )
        
        total_reward += reward
        state = new_state
        
        if terminated or truncated:
            done = True
            
    # エピソード終了後に探索率を減衰させる
    epsilon = min_epsilon + (max_epsilon - min_epsilon) * np.exp(-decay_rate * episode)
    rewards.append(total_reward)

print(f"Training finished over {total_episodes} episodes.")
print(f"Success rate (last 100 episodes): {sum(rewards[-100:])/100}")
print("\nFinal Q-Table Values (First 4 states):")
print(qparam[:4, :])

env.close()
```

## 3. 結果の確認

学習後のエージェントが実際にゴールできるか確認するためのコードです。
`qparam`（学習済みQテーブル）を使います。

```python
# テスト用環境 (描画あり)
test_env = gym.make("FrozenLake-v1", is_slippery=True, render_mode="human")

for i in range(3):
    state, info = test_env.reset()
    done = False
    print(f"\nTest Episode {i+1}")
    
    while not done:
        # 学習済みのQテーブルから最大の行動を選ぶ (貪欲法)
        action = np.argmax(qparam[state, :])
        new_state, reward, terminated, truncated, info = test_env.step(action)
        state = new_state
        
        if terminated or truncated:
            if reward == 1.0:
                print("-> Goal Reached! 🏆")
            else:
                print("-> Fell in a hole... 💀")
            done = True

test_env.close()
```

---

## 次のステップ
Q学習は強力ですが、状態数が膨大になるとテーブル（表）が巨大になりすぎてメモリに乗りません（例：画像入力のゲームなど）。
そこで、Qテーブルの代わりに **ニューラルネットワーク** を使う「DQN」が登場します。

👉 **次の章へ（理論）**: [[T04_DQN_Theory]]

🔙 **前の章へ（理論）**: [[T03_QLearning]]

🔙 **コースマップに戻る**: [[Course_Map]]
