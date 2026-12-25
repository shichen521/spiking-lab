# 10 分钟讲清：Izhikevich 与 Hodgkin-Huxley 脉冲神经元

> 目标：10 分钟内让听众能看懂两个方程、跑出一次放电、说出它们各自什么时候用。
> 配套代码：`projects/spiking-lab`（`verify.ps1` 可复现）。

## 时间分配

| 段 | 时长 | 内容 |
|---|---|---|
| 1 | 1 min | 为什么需要脉冲神经元：速率模型丢了「时间」 |
| 2 | 3 min | Izhikevich：两个变量与一次放电 |
| 3 | 4 min | HH：四个变量、钠/钾电导与动作电位 |
| 4 | 2 min | 数值实现 + 怎么选/怎么跑 |

## 1. 为什么（1 min）

- 传统人工神经元输出连续激活值；脉冲神经元输出**离散时间点**。
- 同一输入幅度，可能因为到达时间不同而结果不同——这正是 SNN 与 STDP 的基础。
- 今天只看单神经元：膜电位怎么动、什么时候发脉冲、代码怎么跑。

## 2. Izhikevich（3 min）

方程：
$$dv/dt = 0.04v^2 + 5v + 140 - u + I,\qquad du/dt = a(bv-u)$$

- 两变量：$v$ 膜电位，$u$ 恢复变量。
- 发放：$v \ge 30$ 时记录脉冲，$v\leftarrow c$，$u\leftarrow u+d$。
- 默认 RS 参数 $a=0.02, b=0.2, c=-65, d=8$。
- 现场结果（400 ms，I=10，20–380 ms）：**9 spikes**；无输入时停在约 −70 mV，无脉冲。
- 关键点：便宜（每步几个乘法）、能切换参数得到 bursting/adapting；适合大规模网络。

## 3. Hodgkin-Huxley（4 min）

方程（省去单位）：
$$C_m dV/dt = I - g_{Na} m^3 h (V-E_{Na}) - g_K n^4 (V-E_K) - g_L(V-E_L)$$

- 门控变量 $m,h,n$ 服从 $\dot x = \alpha_x(V)(1-x)-\beta_x(V)x$。
- 直觉：去极化 → 钠通道快开（$m$ 升）→ 钠内流推动再 depolarize → $h$ 慢关、$n$ 慢开（钾外流）→ 复极化。
- 参数：$g_{Na}=120, g_K=36, g_L=0.3, E_{Na}=50, E_K=-77, E_L=-54.3$。
- 现场结果（100 ms，I=10，10–90 ms）：**6 spikes，Vmax=40.2 mV**；静息约 −65 mV。
- 关键点：有真实波形，但 4 维 + 速率函数→需要 RK4、小步长（dt=0.01 ms）；适合做机制解释和教学。

## 4. 数值实现与选择（2 min）

- 积分：LIF/Izhikevich 用 Euler（dt=0.1）；HH 用 RK4（dt=0.01）。
- 两个坑：Izhikevich 判据是 $v\ge30$（不是 −55）；HH 在 $V=-40/-55$ 的 0/0 用 `expm1` 或极限值。
- 选择：要快、要多模式→Izhikevich；要可解析/最简→LIF；要机制与波形→HH。
- 延伸：`04-stdp.ipynb` 看 STDP 权重窗口；`verify.ps1` 一键跑 33 个测试；`06-numerical-stability.ipynb` 展示解析 f-I 与 dt 收敛。

## 结尾一句

「方向对了，剩下的是把参数和数值细节钉死，让任何人一条命令就能复现。」
