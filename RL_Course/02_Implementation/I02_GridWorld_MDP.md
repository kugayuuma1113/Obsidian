# 第2章：GridWorld で学ぶ価値関数の基本 (Implementation)

ここでは、最もシンプルな「グリッドワールド（格子世界）」を自作し、理論編で学んだ「ベルマン方程式」を使って、各地点（状態）の価値を計算してみます。
ライブラリを使わず、Pythonの基本的な機能だけで実装することで、MDPの内部構造を理解します。

## 1. GridWorld 環境の定義

3x4 のマス目を考えます。
- **スタート (S)**: 左下 (2, 0)
- **ゴール (G)**: 右上 (0, 3)。到達すると報酬 +1。
- **穴 (H)**: (1, 3)。落ちると報酬 -1。
- **壁 (W)**: (1, 1)。移動できない。

座標系: (行, 列)
```
(0,0) (0,1) (0,2) (0,3)[G]
(1,0) (1,1)[W] (1,2) (1,3)[H]
(2,0)[S] (2,1) (2,2) (2,3)
```

## 2. 価値反復法 (Value Iteration) の実装

ベルマン最適方程式を用いて、各マスの価値 $V(s)$ が収束するまで更新し続けます。

```python
import numpy as np

# グリッドの定義 (0: 空白, 1: 壁, 2: 報酬エリア)
# 報酬: ゴール=+1, 穴=-1, その他=0
ROWS = 3
COLS = 4
WALL = (1, 1)
GOAL = (0, 3)
HOLE = (1, 3)

# 各状態の価値 V(s) を初期化
V = np.zeros((ROWS, COLS))

# 行動 (上, 下, 左, 右)
ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]
ACTION_NAMES = ["UP", "DOWN", "LEFT", "RIGHT"]

# パラメータ
GAMMA = 0.9  # 割引率
THETA = 0.001  # 収束判定の閾値

def get_next_state(s, a):
    """ 現在の状態 s から行動 a をとったときの次の状態 s' を返す """
    if s == GOAL or s == HOLE:
        return s  # 終了状態からは移動しない

    next_r, next_c = s[0] + a[0], s[1] + a[1]

    # グリッド外や壁なら移動せず、元の場所に留まる
    if not (0 <= next_r < ROWS and 0 <= next_c < COLS) or (next_r, next_c) == WALL:
        return s
    
    return (next_r, next_c)

def get_reward(s):
    """ 状態 s に到達したときの報酬を返す """
    if s == GOAL:
        return 1.0
    elif s == HOLE:
        return -1.0
    else:
        return 0.0

# --- 価値反復法のメインループ ---
iteration = 0
while True:
    delta = 0  # 更新量の最大値
    new_V = np.copy(V)
    
    for r in range(ROWS):
        for c in range(COLS):
            state = (r, c)
            if state == WALL or state == GOAL or state == HOLE:
                continue  # 壁や終了状態は価値を更新しない（簡略化のため0固定または即時報酬のみ）

            # ベルマン最適方程式: V(s) = max_a [ R(s,a) + gamma * V(s') ]
            # ここでは遷移確率 P(s'|s,a) = 1 (決定的) と仮定
            action_values = []
            for action in ACTIONS:
                next_state = get_next_state(state, action)
                reward = get_reward(next_state)
                # 次の状態の価値を使って計算
                value = reward + GAMMA * V[next_state]
                action_values.append(value)
            
            # 最大の価値を持つ行動を選択
            new_V[state] = max(action_values)
            
            # 更新幅を記録
            delta = max(delta, abs(new_V[state] - V[state]))
    
    V = new_V
    iteration += 1
    
    # 収束判定
    if delta < THETA:
        break

print(f"Converged after {iteration} iterations.")
print("Grid Values:")
print(np.round(V, 2))
```

### 実行結果の読み方
出力される `Grid Values` は、各マスからスタートしたときに得られる期待収益の最大値を表しています。
ゴールの近くほど価値が高くなっていることが確認できます。

## 学習のポイント
このコードでは、**環境のルール（どこに行けばどうなるか）が完全に分かっている** 前提で計算しています。これを「モデルベース」の手法と呼びます。
しかし、現実の問題では環境のルールが未知であることが多いです。その場合に使うのが、次の章で学ぶ **Q学習** などの「モデルフリー」の手法です。

---

## 次のステップ
環境が未知の場合に、試行錯誤で学習する「Q学習」に進みます。

👉 **次の章へ（理論）**: [[T03_QLearning]]

🔙 **前の章へ（理論）**: [[T02_MDP_Bellman]]

🔙 **コースマップに戻る**: [[Course_Map]]
