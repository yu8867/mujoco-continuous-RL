# mujoco-continuous-RL

## 目次

- [タスクと手法](#タスクと手法)
- [結果](#結果)
- [PPO数式](#PPO数式)

## タスクと手法

| タスク | 環境 | 行動 | 実装済みの手法 |
| --- | --- | --- | --- |
| CartPole | 自作 MuJoCo（真下から振り上げ） | 台車への力（1次元） | PPO / DDPG / TD3 |
| Double Pole | 自作 MuJoCo（2段の振子） | 台車への力（1次元） | PPO |
| Arm | 自作 MuJoCo（3関節アーム） | 関節トルク（3次元） | PPO |
| Hopper | Gymnasium `Hopper-v5` | 関節トルク（3次元） | PPO / TD3 |
| HalfCheetah | Gymnasium `HalfCheetah-v5` | 関節トルク（6次元） | PPO |
| Humanoid | Gymnasium `Humanoid-v5` | 関節トルク（17次元） | PPO |

- **PPO**（Proximal Policy Optimization）
- **DDPG**（Deep Deterministic Policy Gradient）
- **TD3**（Twin Delayed DDPG）


## 結果

### CartPole

真下から振り上げて直立させる

<table>
  <tr>
    <th>PPO（100万ステップ）</th>
    <th>DDPG（100万ステップ）</th>
  </tr>
  <tr>
    <td><img src="./src/cartpole/result.gif" alt="CartPole PPO" width="360"/></td>
    <td><img src="./src/cartpole_ddpg/result.gif" alt="CartPole DDPG" width="360"/></td>
  </tr>
</table>

### Double Pole

2段の振子を真下から振り上げる。PPO、1000万ステップ
![Double Pole PPO](./src/double_pole/result.gif)

### Arm

3関節アームの手先をランダムな目標位置へ動かす。PPO、100万ステップ

<table>
  <tr>
    <td><img src="./src/arm/results/result_1.gif" alt="Arm 1" width="280"/></td>
    <td><img src="./src/arm/results/result_2.gif" alt="Arm 2" width="280"/></td>
  </tr>
  <tr>
    <td><img src="./src/arm/results/result_3.gif" alt="Arm 3" width="280"/></td>
    <td><img src="./src/arm/results/result_4.gif" alt="Arm 4" width="280"/></td>
  </tr>
</table>

### Hopper

片足ロボットを前方へ走らせる
<table>
  <tr>
    <th>PPO</th>
    <th>TD3</th>
  </tr>
  <tr>
    <td><img src="./src/hopper/result.gif" alt="Hopper PPO" width="360"/></td>
    <td><img src="./src/hopper_td3/result_td3_400000.gif" alt="Hopper TD3" width="360"/></td>
  </tr>
</table>

### HalfCheetah

2次元のチーター型ロボットを前方へ走らせる。PPO

![HalfCheetah PPO](./src/cheetar/result.gif)

### Humanoid

人型ロボットを歩行させる。PPO

![Humanoid PPO](./src/humanoid/result.gif)

## PPO数式

### TD 誤差

$$
\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)
$$

エピソード終了時は $V(s_{t+1}) = 0$ とする。

### GAE（Generalized Advantage Estimation）
$$
\hat{A}^{GAE}_t = \delta_t + \gamma \lambda \hat{A}^{GAE}_{t+1}
$$

### 方策の比率
$$
r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\mathrm{old}}}(a_t \mid s_t)}
$$

$$
r_t(\theta) = \exp\bigl(\log \pi_\theta(a_t \mid s_t) - \log \pi_{\theta_{\mathrm{old}}}(a_t \mid s_t)\bigr)
$$

### アドバンテージの正規化
ミニバッチ内で平均 0、分散 1 に揃える

$$
\hat{A}^{GAE}_t \leftarrow \frac{\hat{A}^{GAE}_t - \mu}{\sigma + 10^{-8}}
$$

### Actor の損失
クリップした代理目的を最大化

$$
L^{\mathrm{actor}}_\theta = \mathbb{E}_t\bigl[\min\bigl(r_t(\theta)\hat{A}^{GAE}_t,\ \mathrm{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}^{GAE}_t\bigr)\bigr]
$$

### Critic の損失
収益のターゲットは GAE と価値の和

$$
R_t = \hat{A}^{GAE}_t + V(s_t)
$$

$$
L^{\mathrm{critic}}_\theta = \mathrm{MSE}(R_t,\ V(s_t))
$$
