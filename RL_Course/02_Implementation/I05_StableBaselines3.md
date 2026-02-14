# 第5章：Stable Baselines3 で瞬速実装 (Implementation)

モデルフリーの強化学習をゼロから実装するのは大変でしたが、**Stable Baselines3 (SB3)** を使えば、わずか数行で最新のアルゴリズムを実行できます。

ここでは、第4章で苦労して実装した CartPole の攻略を、SB3 の **PPO (Proximal Policy Optimization)** を使っていかに簡単に書けるか体験します。

## 1. ライブラリのセットアップ

```bash
pip install stable-baselines3[extra] gymnasium
```

## 2. PPOによる学習コード

これだけで学習が完結します。

```python
import gymnasium as gym
from stable_baselines3 import PPO

# 1. 環境の作成
env = gym.make("CartPole-v1")

# 2. モデルの定義 (MlpPolicy: 多層パーセプトロン)
model = PPO("MlpPolicy", env, verbose=1)

# 3. 学習の実行 (10,000ステップ)
model.learn(total_timesteps=10000)

# 4. モデルの保存
model.save("ppo_cartpole")

# 5. テスト実行
del model # 一度メモリから消して、ロードし直すデモ
model = PPO.load("ppo_cartpole")

obs, info = env.reset()
for i in range(1000):
    # モデルに行動を予測させる (決定論的に振る舞うなら deterministic=True)
    action, _states = model.predict(obs, deterministic=True)
    
    obs, reward, terminated, truncated, info = env.step(action)
    env.render()
    
    if terminated or truncated:
        obs, info = env.reset()

env.close()
```

### 何が起きているのか？
- **ネットワーク定義不要**: `MlpPolicy` と指定するだけで、最適なニューラルネットワークが自動構築されます。
- **ハイパーパラメータ自動調整**: デフォルトで多くの環境に対応できるパラメータが設定されています。
- **並列処理**: SB3は内部で環境をベクトル化 (Vectorized Environment) し、CPUのマルチコアを使って高速にサンプルを収集します。

## 3. 次の挑戦
基本的な使い方はこれだけです。
次は `LunarLander-v2` (月面着陸) や `BipedalWalker-v3` (二足歩行) など、より難しい環境に挑戦してみてください。

```python
# LunarLanderに挑戦する場合 (Box2Dのインストールが必要)
# pip install gymnasium[box2d]
env = gym.make("LunarLander-v2")
model = PPO("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=100000)
```

---

## コース完了おめでとうございます！ 🎓
これで「ゼロから学ぶ強化学習」コースは終了です。
基礎理論からDQNの実装、そしてモダンなライブラリの使い方まで駆け抜けました。

**これから学ぶべきこと**:
1. **Transformer x RL**: Decision Transformerなどの最新トレンド。
2. **Multi-Agent RL**: 複数のエージェントが協力・敵対する環境。
3. **Sim2Real**: シミュレーションで学習して実機（ロボット）で動かす技術。

学習を続けて、最強のエージェントを作り上げてください！

🔙 **前の章へ（理論）**: [[T05_Advanced_RL]]

🔙 **コースマップに戻る**: [[Course_Map]]
