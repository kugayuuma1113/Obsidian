# 第1章：Gymnasiumの環境構築と基本操作 (Implementation)

このセクションでは、強化学習の標準的なシミュレーション環境である **Gymnasium** (旧 OpenAI Gym) をセットアップし、古典的な制御問題「CartPole（倒立振子）」を実際に動かしてみます。

## 1. ライブラリのセットアップ

### Gymnasium とは
OpenAI Gym の後継プロジェクトで、強化学習エージェントを学習・評価するための標準インターフェースを提供するライブラリです。

### インストール
ターミナルで以下のコマンドを実行してインストールします。

```bash
pip install gymnasium[classic_control]
```
※ `[classic_control]` は CartPole などの基本的な環境を含めるオプションです。

## 2. CartPole 環境を動かす

**CartPole (v1)** は、摩擦のないレール上のカートにポールが取り付けられた環境です。
- **目的**: ポールが倒れないように、カートを左右に動かしてバランスを取る。
- **行動 ($a_t$)**: 0（左に押す） または 1（右に押す）。
- **報酬 ($r_t$)**: ポールが立っている限り、各ステップで +1。

### サンプルコード: ランダムエージェント
まだ学習は行わず、ランダムに行動を選択して環境を動作させてみます。

```python
import gymnasium as gym

# 1. 環境の作成
# render_mode="human" を指定すると、画面に描画されます。
env = gym.make("CartPole-v1", render_mode="human")

# 2. 初期化
# 最初の状態 (observation) と情報 (info) を取得
observation, info = env.reset()

episode_over = False
total_reward = 0

# 3. エピソードのループ
while not episode_over:
    # 現在の環境の状態を可視化（render_mode指定時は自動で行われることが多い）
    # env.render() 
    
    # 行動の選択: ここではランダムに選択 (sample)
    action = env.action_space.sample()
    
    # 行動を実行し、次のステップへ
    # observation: 新しい状態
    # reward: 即時報酬
    # terminated: 失敗して終了（ポールが一定角度以上傾いた等）
    # truncated: 時間切れで終了（ステップ数上限到達）
    observation, reward, terminated, truncated, info = env.step(action)
    
    total_reward += reward
    
    # 終了判定
    episode_over = terminated or truncated

print(f"Episode finished. Total Reward: {total_reward}")

# 4. 環境を閉じる
env.close()
```

### コードの解説
1. `gym.make(...)`: 環境IDを指定してインスタンスを作成します。
2. `env.reset()`: 環境を初期状態に戻します。必ずループの最初に呼びます。
3. `env.step(action)`: 選択した行動を環境に適用します。戻り値として以下が返されます。
    - **observation**: エージェントが見る新しい状態（カートの位置、速度、ポールの角度、角速度など）。
    - **reward**: その行動に対する評価値。
    - **terminated**: タスク失敗または成功による終了フラグ。
    - **truncated**: ステップ数制限などによる打ち切りフラグ。

## 動作確認
このコードを実行すると、CartPoleのウィンドウが開き、カートがランダムに動いてすぐにポールが倒れる（または画面外に出る）様子が確認できます。まだ学習していないため、すぐにエピソードは終了します。

---

## 次のステップ
環境を動かす準備ができました。次は、この環境の中で「どのように報酬を最大化するか」を数理的にモデル化します。

👉 **次の章へ（理論）**: [[T02_MDP_Bellman]]

� **関連する理論**: [[T01_Intro_RL]]

🔙 **コースマップに戻る**: [[Course_Map]]
