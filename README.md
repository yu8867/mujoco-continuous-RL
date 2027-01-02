## Task
- cartpole
- doublepole
- arm search
- hopper
- cheetar

## Method
- PPO (Proximal Policy Optimization)
- DDPG (Deep Deterministic Policy Gradient)
- TD3 (Twin Delayed Deep Deterministic Policy Gradient)

## Result
### cartpole
- PPO (1m step)
![cartpole](./src/cartpole/result.gif)

- DDPG (1m step)
![cartpole](./src/cartpole_ddpg/result.gif)

### double pole
- PPO (10m step)
![doublecart](./src/double_pole/result.gif)

### arm
- PPO (1m step)
![arm](./src/arm/results/result_1.gif)
![arm](./src/arm/results/result_2.gif)

### hopper
- PPO
![hopper](./src/hopper/result.gif)

- TD3
![hopper](./src/hopper_td3/result_td3_400000.gif)

### Cheetar
- PPO
![cheetar](./src/cheetar/result.gif)

### Humanoid
- PPO
![humanoid](./src/humanoid/result.gif)

## PPO
### TD誤差
$δ_{i} = r_{i} + γV(s_{t+1}) - V(s_{t})$
### GAE
$\hat{A}^{GAE}_{t} = δ_{i} + γλ\hat{A}^{GAE}_{t+1}$
### 比率
$r_{t}(\theta) = \frac{\pi_{new(s_{t})}}{\pi_{ref({s_{t}})}}$
### 正規化
$\hat{A}^{GAE}_{t} = \frac{\hat{A}^{GAE}_{t} - \mu}{\sigma + 10^{-8}}$
### 損失関数
#### actor
$L^{actor}_{\theta} = \mathbb{E}_{t}[min(r_{t}(\theta)\hat{A}^{GAE}_{t}, clip(r_{t}(\theta), 1-\epsilon, 1+\epsilon)\hat{A}^{GAE}_{t})]$
#### critic
$R_{t} = \hat{A}^{GAE}_{t} + V(s_{t})$

$L^{critic}_{\theta} = MSE(R_{t}, V(s_{t}))$