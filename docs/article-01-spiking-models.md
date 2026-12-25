# 从 LIF 到 HH：三种脉冲神经元模型的最小可复现实现

> spiking-lab 第 1 篇文章 · 2026-12-25
> 仓库：https://github.com/shichen521/spiking-lab

脉冲神经网络（SNN）的入门材料常常一上来就是大框架，反而让人看不清「膜电位怎么动、什么时候发放、参数为什么这样设」。这篇短文用不到 200 行 numpy 代码，把三种最常用的单神经元模型（LIF、Izhikevich、Hodgkin-Huxley）和一条 STDP 学习规则跑通，并给出固定参数下可复现的数字。

## 1. 三个模型，一句话一个

- **LIF（Leaky Integrate-and-Fire）**：一根 RC 电路。膜电位对输入电流积分、向静息电位泄漏，到阈值就发放并复位。优点是便宜、可解析；缺点是没有真正的动作电位波形。
- **Izhikevich**：两个变量 $(v,u)$ 的二次积分发放模型，用极低代价复现 tonic spiking、bursting 等多种放电模式。
- **Hodgkin-Huxley（HH）**：四个变量 $(V,m,h,n)$ 的电导模型，有真实的钠/钾通道门控，能画出动作电位的上升与复极化。

数值上，LIF 用 Euler（dt=0.1 ms），Izhikevich 用 Euler（dt=0.1 ms），HH 用 RK4（dt=0.01 ms，HH 的刚性需要更小步长和更高阶积分）。

## 2. 可复现结果（固定参数）

| 模型 | 参数 / 驱动 | 结果 |
|---|---|---|
| LIF | tau_m=20ms, Vrest=-65, Vreset=-70, Vth=-55, Rm=10MΩ；200ms，I=1.5nA（20–180ms） | 5 spikes |
| Izhikevich | a=0.02, b=0.2, c=-65, d=8；400ms，I=10（20–380ms） | 9 spikes |
| HH | Cm=1, gNa=120, gK=36, gL=0.3, ENa=50, EK=-77, EL=-54.3；100ms，I=10µA/cm²（10–90ms） | 6 spikes，Vmax=40.2mV |
| STDP | A+=0.01, A-=0.0105, tau=20ms；pre=[10,40]，post=[20,50]，w0=0.5 | w=0.509621 |

一键复现（33 个测试 + 6 个 notebook 全执行；含 Brian2 跨模拟器校验、解析 f-I 与 HH dt 收敛断言）：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File projects\spiking-lab\verify.ps1
# -> SPIKING_LAB_VERIFY: PASS
```

## 3. 三个容易踩的坑

1. **Izhikevich 的发放判据是 $v \ge 30$，不是 $V_{th}$**。复位在检测之后做（$v \leftarrow c$，$u \leftarrow u+d$），否则会看到 −65 起步、然后一直漂到 −70 的静息行为。
2. **HH 的速率函数有 0/0 奇点**：$\\alpha_m(V)=0.1(V+40)/(1-e^{-(V+40)/10})$ 在 $V=-40$ 处要取极限 1.0，$\\alpha_n$ 在 $V=-55$ 处取 0.1。用 `expm1` 或显式判近零可避免 NaN。
3. **STDP 多对脉冲时权重是顺序累积的**：对每对 (pre,post) 求 $\\Delta w$ 并裁剪到 $[w_{min}, w_{max}]$；输入列表顺序不影响结果（内部先排序），但同一事件序列的权重变化是路径依赖的（先发生 LTP 再发生 LTD 会被上限截断）。

## 4. 下一步

- W3–4：HH/Izhikevich 的 10 分钟讲清（讲稿见 `docs/talk-hh-izhikevich-10min.md`）。
- W5–8：在 LIF 网络上加 STDP 做玩具任务（如脉冲序列自组织），并给出基准与 v0.1 release。
- 外部反馈：欢迎 issue 指出参数/数值问题；后续会把 notebook 执行结果接到 CI。

## 引用与边界

- Hodgkin & Huxley (1952), *A quantitative description of membrane current and its application to conduction and excitation in nerve*, J. Physiol.
- Izhikevich (2003), *Simple model of spiking neurons*, IEEE TNN.
- 本实现面向教学复现：HH 用经典参数、无温度缩放；STDP 为 pair-based 最简形式，不含三脉冲/稳态项。
