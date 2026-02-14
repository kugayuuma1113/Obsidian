# 第2章：マルコフ決定過程 (MDP) とベルマン方程式 (Theory)

## 1. マルコフ性 (Markov Property)

強化学習の問題を数式で扱うための重要な前提が **「マルコフ性」** です。
これは、「未来の状態は、**現在の状態と行動のみ** に依存し、過去の履歴には依存しない」という性質を指します。

数式で表すと以下のようになります。

$$
P(s_{t+1} | s_t, a_t, s_{t-1}, a_{t-1}, \dots) = P(s_{t+1} | s_t, a_t)
$$

つまり、現在の状態 $s_t$ に「意思決定に必要なすべての情報」が含まれていると仮定します。

## 2. マルコフ決定過程 (MDP)

強化学習のタスクは、**マルコフ決定過程 (Markov Decision Process, MDP)** として定式化されます。
MDPは以下の5つの要素（タプル）で定義されます。

$$
\mathcal{M} = \langle \mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma \rangle
$$

| 記号 | 意味 | 説明 |
| :--- | :--- | :--- |
| $\mathcal{S}$ | 状態集合 (State Space) | あり得るすべての状態の集合。 |
| $\mathcal{A}$ | 行動集合 (Action Space) | エージェントが取れるすべての行動の集合。 |
| $\mathcal{P}$ | 遷移確率 (Transition Probability) | $s$ で $a$ をした時に $s'$ に移動する確率。<br> $P(s' | s, a)$ |
| $\mathcal{R}$ | 報酬関数 (Reward Function) | $s$ で $a$ をした時に得られる期待報酬。<br> $R(s, a) = \mathbb{E}[r_{t+1} | s_t=s, a_t=a]$ |
| $\gamma$ | 割引率 (Discount Factor) | 未来の報酬をどれだけ重視するか ($0 \le \gamma \le 1$)。 |

## 3. 状態価値関数とベルマン方程式

エージェントの目的は、収益（割引報酬和）を最大化することです。
ある状態 $s$ が「どれくらい良い状態か」を表すのが **状態価値関数 (State Value Function) $V(s)$** です。

### ベルマン期待方程式 (Bellman Expectation Equation)
ある方策 $\pi$ に従うときの状態 $s$ の価値 $V_\pi(s)$ は、**「現在の報酬」** と **「次の状態の価値」** の和として再帰的に定義できます。

$$
V_\pi(s) = \sum_{a \in \mathcal{A}} \pi(a|s) \sum_{s' \in \mathcal{S}} P(s'|s, a) \left[ R(s, a) + \gamma V_\pi(s') \right]
$$

この式は、「今日の価値は、今日の晩御飯（即時報酬）と、明日の生活水準（次状態の価値）で決まる」と解釈できます。

### ベルマン最適方程式 (Bellman Optimality Equation)
最適な方策 $\pi^*$ に従ったときの最大の価値 $V^*(s)$ は、常に最も良い行動を選んだ場合の値となります。

$$
V^*(s) = \max_{a} \sum_{s' \in \mathcal{S}} P(s'|s, a) \left[ R(s, a) + \gamma V^*(s') \right]
$$

この $V^*(s)$ を求めることが、強化学習の大きな目標の一つです（Q学習などはこれを近似的に求めます）。

---

## 次のステップ
数式だけではイメージしづらいため、シンプルな「グリッドワールド（格子世界）」を使って、実際に価値がどのように計算されるかを見てみましょう。

👉 **実装編へ進む**: [[I02_GridWorld_MDP]]

🔙 **前の章へ（理論）**: [[T01_Intro_RL]]

🔙 **コースマップに戻る**: [[Course_Map]]
