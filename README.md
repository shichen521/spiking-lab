# spiking-lab

公开可复现的脉冲神经网络（SNN）建模实验室：**LIF / Izhikevich / AdEx / HH + STDP**，固定随机种子，中文 notebook + tests + CI + 一键校验。

> 状态：**W1–2 本地完成（2026-12-25）**；**2027-01-01 增补网络级 Brian2 跨模拟器校验、统计指标对照、边界回归、稀疏 CSR 网络、电导突触网络、在线网络级 STDP（稠密、稀疏 CSR、稠密电导、稀疏电导 CSR）、网络 STDP 诊断图（电导与电流型）、一键发布验收脚本 verify_release.py、稳态突触缩放 homeostasis.py、在线稳态缩放（电流型稠密/稀疏与电导型稠密/稀疏 STDP 循环内按 `homeostasis_interval` 周期把 E→E 正权均值拉回 `homeostasis_target_mean`）、三脉冲 all-to-all triplet STDP（电流型与电导型稠密/稀疏 STDP 均可选慢痕迹三脉冲项，Round 22–23）、多巴胺调制三因子 STDP（电流型稠密/稀疏 STDP 可选：per-edge 资格痕迹 + 全局多巴胺，按 `dw/dt = c·(n − baseline)` 解析积分，Round 24）；稠密/稀疏电导与电流型网络 STDP 均共用同一动力学核心并加同矩阵等价测试（200 tests）**：9 个中文 notebook + 200 个测试全 PASS（`SPIKING_LAB_VERIFY: PASS`）；GitHub 仓库已公开：https://github.com/shichen521/spiking-lab （CI `51895097543` / `51895097914` 均 success，旧提交；本轮提交未 push）；Release v0.1.0：https://github.com/shichen521/spiking-lab/releases/tag/v0.1.0 （wheel + sdist 附件）。

## 快速结果（固定种子/参数，可由 `verify.ps1` 复现）

| 模型 | 驱动 | 结果 |
|---|---|---|
| LIF | 200 ms, I=1.5 nA (20–180 ms) | 5 spikes |
| Izhikevich | 400 ms, I=10 (20–380 ms) | 9 spikes |
| AdEx | 1000 ms, I=700 pA, b=0 / b=80.5 pA | 30 spikes / 9 spikes（适应；首次 24.8 ms） |
| HH | 100 ms, I=10 µA/cm² (10–90 ms) | 6 spikes, vmax 40.2 mV |
| STDP | pre=[10,40] ms, post=[20,50] ms, w0=0.5 | w≈0.509621（4 对脉冲净 LTP；单对 +10ms → Δw≈+0.00607） |
| SNN toy task | 2 突触，60 次线索 A+教师配对，线索 B 不配对 | final w=[0.9673, 0.5]；测试 A 发放 [10.0] ms，B 不发放 |
| 跨模拟器校验 | LIF (200 ms, I=1.5 nA) + Izhikevich (400 ms, I=10) + HH (100 ms, I=10) + AdEx (500 ms, I=700 pA)，dt=0.1/0.01 ms, Euler/RK4 | 与 Brian2 2.11.0 轨迹最大差：LIF 1.35e-13 mV、Izhikevich 4.92e-12、HH 8.52e-13、AdEx v 2.77e-10 / w 1.02e-12；发放 7/7、10/10、7/7、5/5，时间戳完全一致 |
| 网络级跨模拟器校验 | 80 兴奋 + 20 抑制 LIF 网络（300 ms, seed=0, dt=0.1 ms） | 与 Brian2 2.11.0 的 613/613 发放逐神经元时间戳一致（最大差 5.68e-14 ms），逐神经元发放计数一致 |
| 网络统计指标对照 | 同一网络（300 ms, seed=0）；群体率直方图/Fano 用 10 ms 分箱 | 平均发放率 20.4333 Hz、群体率直方图 30 箱、逐神经元 Fano（均值 0.7957）、逐神经元 ISI CV（99 个 ≥3 发放神经元，均值 0.0532）：ours vs Brian2 最大绝对差：平均率/直方图/Fano 为 0，ISI CV 6.38e-16（阈值 1e-9） |

## 基准与玩具任务

- f-I 曲线：`python benchmarks\fi_curve.py` → `benchmarks/results/fi_curve.{md,json}`
- STDP 关联：`python benchmarks\toy_stdp_learning.py` → `benchmarks/results/toy_stdp.json`
- SNN 线索学习：`python benchmarks\toy_task.py` → `benchmarks/results/toy_task.json`
- 基准图：`python benchmarks\plot_results.py` → `docs/images/{fi_curves,stdp_learning,toy_task,dt_convergence,lif_analytic,adex_adaptation,network_conductance_stdp_diagnostics,network_conductance_stdp_sparse_diagnostics,network_stdp_diagnostics,network_stdp_sparse_diagnostics}.png`
- 跨模拟器校验（LIF + Izhikevich + HH + AdEx + STDP）：`python benchmarks\compare_brian2_lif.py` → `benchmarks/results/brian2_lif_crosscheck.json`（需 `pip install brian2`；无 brian2 时对应 pytest 自动跳过）
- 网络级跨模拟器校验（80+20 LIF 网络，613 发放）：`python benchmarks\compare_brian2_network.py` → `benchmarks/results/brian2_network_crosscheck.json`（需 brian2；Brian2 用等效 tau_syn_eff 使 Euler 衰减因子与 exp(-dt/tau_syn) 逐位等价）
- 网络统计指标对照（平均发放率 / 群体率直方图 / Fano / ISI CV）：`python benchmarks\compare_brian2_network_stats.py` → `benchmarks/results/brian2_network_stats_crosscheck.json`（需 brian2）
- 稀疏网络扩展性基准（稠密 vs CSR，N=100→10,000）：`python benchmarks\network_sparse_scaling.py` → `benchmarks/results/network_sparse_scaling.json`
- 电导突触网络跨模拟器校验（AMPA/GABA_A 型指数电导 + 反转电位，80E+20I，753 发放）：`python benchmarks\compare_brian2_conductance.py` → `benchmarks/results/brian2_conductance_crosscheck.json`（需 brian2）
- 在线网络级 STDP 演示（稠密 LIF 80E+20I，300 ms，seed=0）：`python benchmarks\network_stdp_demo.py` → `benchmarks/results/network_stdp_demo.json`：830 个已有兴奋性突触改变（441 增强 / 389 减弱，max|Δw|=0.06290 nA），抑制权重不变、无新连接、权重限幅有效；基线 613 发放 / 20.43 Hz → STDP 620 发放 / 20.67 Hz。
- 稀疏在线网络级 STDP 演示（稀疏 CSR LIF 800E+200I，100 ms，seed=0，p=0.1）：`python benchmarks\network_stdp_sparse_demo.py` → `benchmarks/results/network_stdp_sparse_demo.json`：存储 99,439 个突触；基线 1,664 发放（16.64 Hz）→ STDP 1,662 发放（16.62 Hz）；69,112 个已有兴奋性突触改变（35,048 增强 / 34,064 减弱，max|Δw|=0.01987 nA，sum Δw=1.3643 nA），抑制权重不变、无新连接、权重限幅有效。
- 电导型在线网络级 STDP 演示（稠密电导 LIF 80E+20I，300 ms，seed=0）：`python benchmarks\network_conductance_stdp_demo.py` → `benchmarks/results/network_conductance_stdp_demo.json`：存储 1,033 个突触（830 个可塑兴奋性突触）；基线 753 发放（25.10 Hz）→ STDP 777 发放（25.90 Hz）；820 个已有兴奋性突触改变（485 增强 / 335 减弱，max|Δw|=0.007635 µS，sum Δw=0.31893 µS），抑制权重不变、无新连接、权重限幅有效、delta 一致。
- 稀疏电导型在线网络级 STDP 演示（稀疏 CSR 电导 LIF 80E+20I，300 ms，seed=0）：`python benchmarks\network_conductance_stdp_sparse_demo.py` → `benchmarks/results/network_conductance_stdp_sparse_demo.json`：存储 1,052 个突触（813 个可塑兴奋性突触）；基线 558 发放（18.60 Hz）→ STDP 559 发放（18.63 Hz）；751 个已有兴奋性突触改变（464 增强 / 287 减弱，max|Δw|=0.007823 µS，sum Δw=0.21747 µS），抑制权重不变、无新连接、权重限幅有效、delta 一致、CSR 格式。
- 网络 STDP 诊断图（稠密/稀疏电导、稠密/稀疏电流）：`python benchmarks\plot_results.py` → `docs/images/network_conductance_stdp_diagnostics.png`、`docs/images/network_conductance_stdp_sparse_diagnostics.png`、`docs/images/network_stdp_diagnostics.png` 与 `docs/images/network_stdp_sparse_diagnostics.png`（每个网络 2×2：baseline/STDP 发放栅格、10 ms 群体发放率、初始 vs STDP 后可塑兴奋性权重直方图；数据来自对应 STDP benchmark JSON 的 `diagnostics` 数组，`tests/test_network_stdp_diagnostics.py` 2 个测试校验电导/电流数组与汇总一致）。
- 电流型网络 STDP 诊断图（2027-01-01 Round 17）：稠密电流（80E+20I，300 ms，613→620 发放，830 个可塑兴奋性突触中 830 个改变）与稀疏 CSR 电流（800E+200I，100 ms，1,664→1,662 发放，79,649 个可塑兴奋性突触中 69,112 个改变）两份 benchmark JSON 新增 `connectivity.plastic_excitatory_synapses` 与 `diagnostics`（发放时间/神经元索引、初始/最终已连接可塑兴奋性权重 nA）；`benchmarks/plot_results.py` 按数组键自动标注 µS/nA 并生成 `network_stdp_diagnostics.png` 与 `network_stdp_sparse_diagnostics.png`；新增 `test_current_network_stdp_diagnostics_match_summaries`，总测试 92 passed；`verify.ps1` 92 passed in 13.25s PASS；Round 17 干净重建：wheel 16,186 B / sdist 534,466 B，sdist 解压 92 passed（12.51 s），fresh venv wheel smoke 0.1.0、9 keys、CSR (15,15)、weight_updates 0.0、spikes 15。
- 稳态突触缩放演示（2027-01-01 Round 19）：`python benchmarks\homeostasis_demo.py` → `benchmarks/results/homeostasis_demo.json`：稠密电流 LIF 80E+20I（300 ms，seed=0，基线 613 发放 → STDP 620 发放）上，663 个已有 E→E 正权连接均值 0.10000 → 0.10110 nA（+1.10%）；乘性缩放因子 0.98910 后均值回到 0.10000 nA；零权重、抑制权重、连接模式不变，权重限幅 [0,1] nA 有效、0 个裁剪；`homeostasis.py` 支持 dense 与 CSR 输入（CSR 保留 indptr/indices）。
- 电导型在线稳态突触缩放演示（2027-01-01 Round 21）：`python benchmarks\homeostasis_online_conductance_demo.py` → `benchmarks/results/homeostasis_online_conductance_demo.json`：80E+20I 稠密电导 LIF（3000 ms，seed=0，a+=0.005/a-=0.0025 µS，interval=100 ms，target=0.01 µS）无控制 E→E 正权均值 0.01000→0.05746 µS（+474.65%，31.07% 顶到 w_max=0.1 µS，90174 发放/300.58 Hz）；受控 30 事件后终值正权均值 0.01000 µS（drift 0.0%）、max 0.02835、0 条顶到 w_max、1 条被 STDP 压到 0（662 条正权连接）、69325 发放/231.08 Hz，全部 checks=true。`verify_release.py` smoke 增加电导稀疏在线稳态调用（稀疏 CSR、2 事件、零 STDP 更新时 E→E 正权均值 0.02 µS）。
- 三脉冲 STDP 演示（2027-01-01 Round 22）：`python benchmarks\triplet_stdp_demo.py` → `benchmarks/results/triplet_stdp_demo.json`：电流型 LIF 80E+20I（300 ms，seed=0，a+=0.01/a-=0.0105），在 i_bg=1.1–1.6 的 5 档驱动下对比配对 STDP 与 triplet（a3+=0.0062、a3-=0.00023、tau+=101 ms、tau-=110 ms）；E→E 已有连接平均 |Δw| 比值（triplet/pair）随驱动单调上升 1.38→1.67→2.05→2.78→4.94，triplet 均值变化全为正、权重有界且有限、结构零权与抑制行保持、稀疏 CSR 结果含在 JSON，8 个 checks 全 true。
- 电导型三脉冲 STDP 演示（2027-01-01 Round 23）：`python benchmarks\triplet_stdp_conductance_demo.py` → `benchmarks/results/triplet_stdp_conductance_demo.json`：稠密电导型 LIF 80E+20I（300 ms，seed=0，a+=0.001/a-=0.00105 µS），在 i_bg=1.1–1.6 的 5 档驱动下对比配对 STDP 与 triplet（a3+=6.2e-05、a3-=2.3e-06、tau+=101 ms、tau-=110 ms）；E→E 已有连接平均 |Δw| 比值（triplet/pair）随驱动单调上升 1.30→1.35→1.68→2.54→5.25，triplet 均值变化全为正（0.00077→0.00756 µS）、权重有界且有限、0 条顶到 w_max=0.1 µS、结构零权与抑制行保持、稀疏 CSR 结果含在 JSON，8 个 checks 全 true。
- 电导 STDP 共享核心（2027-01-01 Round 15）：`simulate_lif_network_conductance_stdp` 与 `simulate_lif_network_conductance_stdp_sparse` 校验/采样后都委托 `spiking_lab.plasticity._simulate_conductance_stdp_dynamics(weights, ...)`；同一峰值电导权重矩阵的 dense `ndarray` 与 CSR 副本核心结果逐发放/逐权重/逐计数一致（测试断言：零学习幅值与默认学习幅值两组，CSR 路径返回 CSR）。稠密公开接口与原实现一致；稀疏公开接口仍返回 CSR。
- 时间步收敛（HH RK4）：`python benchmarks\dt_convergence.py` → `benchmarks/results/dt_convergence.json`
- AdEx 适应：`python benchmarks\adex_adaptation.py` → `benchmarks/results/adex_adaptation.{md,json}`（I=0–900 pA，b=0 vs b=80.5 pA）
- LIF 解析 f-I 对照：`python benchmarks\lif_analytic.py` → `benchmarks/results/lif_analytic.json`（解析周期 `T = t_ref + tau_m ln((v_inf-v_reset)/(v_inf-v_th))`，仿真 ISI 相对误差 <1%）

- 数值稳定性 notebook：`notebooks/06-numerical-stability.ipynb`（LIF 解析 f-I + HH RK4 dt 收敛）
- 网络 notebook：`notebooks/07-balanced-network.ipynb`（80 兴奋 + 20 抑制 LIF 网络、栅格图、发放率分布、种子复现）
- 网络统计 notebook：`notebooks/08-network-statistics.ipynb`（群体发放率直方图、Fano 因子、ISI CV，全部由 `spiking_lab.analysis` 计算）
- AdEx notebook：`notebooks/09-adex.ipynb`（指数膜电位 + 自适应电流 w；b=0 持续发放 30 次 vs b=80.5 pA 适应后 9 次）

![f-I curves](docs/images/fi_curves.png)
![STDP learning](docs/images/stdp_learning.png)
![SNN toy task](docs/images/toy_task.png)
![HH dt convergence](docs/images/dt_convergence.png)
![LIF analytic f-I](docs/images/lif_analytic.png)
![AdEx adaptation](docs/images/adex_adaptation.png)
![Dense conductance STDP diagnostics](docs/images/network_conductance_stdp_diagnostics.png)
![Sparse CSR conductance STDP diagnostics](docs/images/network_conductance_stdp_sparse_diagnostics.png)
![Dense current-based STDP diagnostics](docs/images/network_stdp_diagnostics.png)
![Sparse CSR current-based STDP diagnostics](docs/images/network_stdp_sparse_diagnostics.png)

## 目标（12 个月）

- 1 个公开可复现的神经建模套件（本仓库）
- 1 页作品集
- ≥3 条外部采用证据（merged PR / issue / 课程采用 / 反馈）
- 同时 D gate1 ≥ 70

## 目录结构

```
spiking-lab/
├─ LICENSE
├─ README.md
├─ pyproject.toml
├─ verify.ps1                 # 一键校验：pytest（自动探测可用的 python / py -3 / python3）
├─ verify_release.py          # 一键发布验收：build wheel/sdist → sdist pytest → fresh venv wheel smoke
├─ src/spiking_lab/           # 包源码（models / stdp / tasks / network / plasticity / homeostasis / analysis）
├─ tests/                     # pytest 测试（200 个，含 8 个可选 Brian2 跨校验 + 9 个 notebook 执行 + 1 个文档数字一致性校验 + 5 个稀疏网络测试 + 5 个电导网络测试 + 25 个网络级 STDP 测试：稠密电流 7（含共享核心同矩阵稠密/CSR 等价）+ 稀疏电流 5 + 电导 6（含共享核心同矩阵稠密/CSR 等价）+ 稀疏电导 5 + 2 个网络 STDP 诊断数据一致性测试（电导/电流）+ 2 个发布验收脚本测试 + 5 个稳态突触缩放测试 + 15 个在线稳态缩放测试 + 16 个电导在线稳态缩放测试 + 24 个三脉冲 STDP 测试 + 24 个电导三脉冲 STDP 测试 + 22 个奖赏调制 STDP 测试）
├─ benchmarks/                # f-I 曲线 + STDP / SNN 玩具任务
├─ docs/                      # 文章、讲稿
└─ notebooks/                 # 中文 notebook 01–09
```

## 复现

```powershell
# 建议在项目目录内，用 Python 3.10+（依赖：numpy、scipy、pytest）
powershell -NoProfile -ExecutionPolicy Bypass -File projects\spiking-lab\verify.ps1
# verify.ps1 依次探测 python → py -3 → python3，选第一个能 import numpy 与 pytest 的解释器；
# 也可显式指定：powershell -NoProfile -ExecutionPolicy Bypass -File projects\spiking-lab\verify.ps1 -Python "C:\Path\python.exe"

# 发布验收（Round 18 新增；在项目目录内）
py -3 verify_release.py
# 默认输出到 tmp\release-verify-<timestamp>，可用 --outdir <新目录> 指定；打印 SPIKING_LAB_RELEASE_VERIFY: PASS
```

## 安装与发布（v0.1.0 本地产物）

```powershell
cd projects\spiking-lab
python -m build                      # 需要 setuptools + build
python -m pip install dist\spiking_lab-0.1.0-py3-none-any.whl
```

- wheel：`dist/spiking_lab-0.1.0-py3-none-any.whl`（9,816 B，sha256 `44bb88880853045b0609805f5762da284cb2c2a6d9b6680affb1260fa69a8dac`）
- sdist：`dist/spiking_lab-0.1.0.tar.gz`（48,760 B，sha256 `aac472ed1f08ad493d453eab9c1bfbfeeb6825aa59b171e9acab8c16a720885d`；MANIFEST.in 已包含 notebooks/、benchmarks/、tests/、CHANGELOG、CITATION）
- 发布说明：`docs/release-v0.1.md`；变更记录：`CHANGELOG.md`；引用：`CITATION.cff`

## 路线（W1–W12）

- W1–2：LIF / Izhikevich / HH 三个 notebook + 测试全 PASS + public（https://github.com/shichen521/spiking-lab，2026-12-26 已公开推送、CI 通过），D 台账记 3 条（2026-12-26 扩至 9 个 notebook、49 tests）
- W3–4：HH/Izhikevich 10 分钟讲清；第 1 个神经 OSS PR；第 1 篇文章
- W5–8：基准 + SNN 玩具任务；v0.1 release；≥3 个外部反馈
- W9–12：gate1 预检；作品集 v1；2027-01-15 前收口 L6 在途 PR

## D 关联（gate1 口径）

- **假设 H1**：固定种子与显式刺激下，LIF/Izhikevich/HH 复现文献级发放特性（f-I 单调上升、HH 动作电位峰值 ~40 mV），STDP 复现时序依赖（前-后配对 LTP、后-前配对 LTD 方向），可作为全脑仿真（WBE）局部神经元节点的可复现保真度基线。
- **结果（本地，可复现）**：f-I 曲线（`benchmarks/results/fi_curve.json`）中 LIF 在 I=0→2 nA 发放率由 0 升至 46 Hz、Izhikevich 由 0 升至 44 Hz、HH 由 0 升至 80 Hz；HH vmax=40.2 mV；STDP 单对 +10 ms → Δw≈+0.00607（LTP）；SNN 玩具任务线索 A+教师配对后 w_A 0.5→0.9673、线索 B 保持 0.5（测试 A 发放、B 不发放）。跨模拟器校验（`benchmarks/results/brian2_lif_crosscheck.json`）与 Brian2 2.11.0：LIF Euler 最大差 1.35e-13 mV（7/7 发放时间戳一致），Izhikevich v/u 最大差 4.92e-12 / 1.07e-14（10/10），HH RK4 最大差 8.52e-13 mV（7/7），AdEx Euler 最大差 v 2.77e-10 / w 1.02e-12（5/5）；STDP 单对 +10 ms/−10 ms 权重变化与 Brian2 event-driven 规则一致（Δw=+0.0060653 / −0.0063686，差 <1e-9）；HH RK4 在 I=10、20 ms 下 dt 从 0.05 减到 0.00625 ms，终值误差 2.27e-5→8.00e-9 mV，观测收敛阶 3.68/3.86/3.94（四阶），dt=0.1 ms 溢出。 LIF 解析 f-I：I=1.2–2.0 nA 仿真 ISI 与闭式解相对误差 <1%（0.5–0.6%），阈值以下（I≤1.0）不发放；网络级跨模拟器校验（`benchmarks/results/brian2_network_crosscheck.json`）80E+20I LIF 网络（300 ms, seed=0）与 Brian2 2.11.0 的 613/613 发放逐神经元时间戳一致（最大差 5.68e-14 ms）、逐神经元计数一致；网络统计指标（`benchmarks/results/brian2_network_stats_crosscheck.json`）平均发放率 20.4333 Hz、10 ms 分箱群体率直方图（30 箱）、逐神经元 Fano（均值 0.7957）与 ISI CV（99 个 ≥3 发放神经元，均值 0.0532）两端最大绝对差：平均率/直方图/Fano 为 0，ISI CV 为 6.38e-16（阈值 1e-9）。结论：H1 在本地数据上成立（尚缺外链与外部采用证据）。
- **稀疏网络扩展（2027-01-01，`benchmarks/results/network_sparse_scaling.json`）**：`simulate_lif_network_sparse` 直接采样稀疏 CSR 连接（每个突触前神经元出度 ~ Binomial(N, p)，再均匀选互异突触后目标，分布等价于稠密版的独立 Bernoulli），内存 O(synapses) 而非 O(N²)。基准（100 ms，dt=0.1 ms，seed=0）：dense N=1000 权重存储 8,000,000 B、0.155 s、1803 发放；sparse N=10,000（8000E+2000I，p=0.02）nnz=1,999,379、权重存储 24,032,552 B、3.361 s、14,260 发放（时间为本机实测，会随机器波动；发放数与存储为确定性值）。同一权重矩阵下稀疏与稠密动力学逐发放时间戳完全一致（测试断言）。
- **电导突触网络（2027-01-01，`benchmarks/results/brian2_conductance_crosscheck.json`）**：新增 `simulate_lif_network_conductance` / `_sparse`，突触电流由指数衰减电导与反转电位驱动（`tau_m dv/dt = -(v-v_rest) - r_m g_e (v-e_exc) - r_m g_i (v-e_inh) + r_m i_bg`，g 单位 µS，E_exc=0 mV，E_inh=-80 mV，tau_exc=5 ms，tau_inh=10 ms，g_exc=0.01 µS，g_inh=0.05 µS）。80E+20I（300 ms，seed=0）本机 753 发放，与 Brian2 2.11.0 753/753 逐神经元时间戳一致（最大差 5.68e-14 ms，逐神经元计数一致）；同权重稠密 vs 稀疏发放一致（测试断言）；40E+10I（200 ms，seed=0）基准 187 发放，移除抑制电导 g_inh=0 后 343 发放、移除兴奋电导 g_exc=0 后 135 发放，验证电导的驱动与分流方向。
- **在线网络级 STDP（2027-01-01，`benchmarks/results/network_stdp_demo.json`）**：`spiking_lab.plasticity.simulate_lif_network_stdp` 在稠密电流型 LIF 网络上实现在线配对型 STDP（pre/post 指数痕迹，`a_plus=0.01`、`a_minus=0.0105`、`tau_plus=tau_minus=20 ms`、`w∈[0,1] nA`）；仅已有兴奋性连接可塑，抑制连接固定，零权重位置不产生新连接。80E+20I（300 ms，seed=0）：830 个突触发生改变（441 增强 / 389 减弱，max|Δw|=0.06290 nA，sum Δw=1.1039 nA），基线 613 发放 / 20.43 Hz → STDP 620 发放 / 20.67 Hz；零学习幅值时与 `simulate_lif_network` 逐发放与逐权重完全一致（测试断言）。限制：未实现 triplet/奖赏调制/结构可塑性。
- **稀疏在线网络级 STDP（2027-01-01，`benchmarks/results/network_stdp_sparse_demo.json`）**：`spiking_lab.plasticity.simulate_lif_network_stdp_sparse` 把同一在线配对型 STDP 规则接到稀疏 CSR 电流型 LIF 网络（`weights` / `initial_weights` / `weight_delta` 均为 CSR；仅已有正权兴奋性边可塑，抑制固定、零权重不建立新连接、限幅到 `[w_min, w_max]`）。800E+200I（p=0.1，100 ms，seed=0）：存储 99,439 个突触；基线 1,664 发放（16.64 Hz）→ STDP 1,662 发放（16.62 Hz）；69,112 个突触发生改变（35,048 增强 / 34,064 减弱，max|Δw|=0.01987 nA，sum Δw=1.3643 nA），抑制权重不变、无新连接、权重限幅有效；零学习幅值时与 `simulate_lif_network_sparse` 逐发放/逐权重完全一致（测试断言）。限制：稀疏 STDP 仅限已有兴奋性连接；未实现 triplet/奖赏调制/结构可塑性。
- **电导型在线网络级 STDP（2027-01-01，`benchmarks/results/network_conductance_stdp_demo.json`）**：`spiking_lab.plasticity.simulate_lif_network_conductance_stdp` 把同一在线配对型 STDP 规则接到稠密电导型 LIF 网络（µS 电导、反转电位 `E_exc=0 mV` / `E_inh=-80 mV`；默认 `a_plus=0.001 µS`、`a_minus=0.00105 µS`、`tau_plus=tau_minus=20 ms`、`w∈[0,0.1] µS`；仅已有正权兴奋性连接可塑，抑制固定、不新建连接、限幅有效）。80E+20I（300 ms，seed=0）：存储 1,033 个突触（830 个可塑兴奋性突触）；基线 753 发放（25.10 Hz）→ STDP 777 发放（25.90 Hz）；820 个兴奋性突触改变（485 增强 / 335 减弱，max|Δw|=0.007635 µS，sum Δw=0.31893 µS），抑制权重不变、无新连接、权重限幅有效、`weight_delta` 与 `weights - initial_weights` 一致；零学习幅值时与 `simulate_lif_network_conductance` 逐发放/逐权重/`v_final` 完全一致（测试断言）。限制：未实现 triplet/奖赏调制/结构可塑性。
- **稀疏电导型在线网络级 STDP（2027-01-01，`benchmarks/results/network_conductance_stdp_sparse_demo.json`）**：`spiking_lab.plasticity.simulate_lif_network_conductance_stdp_sparse` 把同一在线配对型 STDP 规则接到稀疏 CSR 电导型 LIF 网络（`weights`/`initial_weights`/`weight_delta` 均为 CSR；默认 `a_plus=0.001 µS`、`a_minus=0.00105 µS`、`tau_plus=tau_minus=20 ms`、`w∈[0,0.1] µS`；仅已有正权兴奋性连接可塑，抑制固定、不新建连接、限幅有效）。80E+20I（300 ms，seed=0）：存储 1,052 个突触（813 个可塑兴奋性突触）；基线 558 发放（18.60 Hz）→ STDP 559 发放（18.63 Hz）；751 个兴奋性突触改变（464 增强 / 287 减弱，max|Δw|=0.007823 µS，sum Δw=0.21747 µS），抑制权重不变、无新连接、权重限幅有效、`weight_delta` 与 `weights - initial_weights` 一致；零学习幅值时与 `simulate_lif_network_conductance_sparse` 逐发放/逐权重/`v_final` 完全一致（测试断言）。限制：未实现 triplet/奖赏调制/结构可塑性。
- **网络 STDP 诊断图（2027-01-01，`benchmarks/plot_results.py`）**：`docs/images/network_conductance_stdp_diagnostics.png`、`docs/images/network_conductance_stdp_sparse_diagnostics.png`、`docs/images/network_stdp_diagnostics.png` 与 `docs/images/network_stdp_sparse_diagnostics.png`，每个网络 2×2 面板：baseline/STDP 发放栅格（电导稠密 753→777、电导稀疏 558→559；电流稠密 613→620、电流稀疏 1,664→1,662 发放）、10 ms 分箱群体发放率（Hz）、初始 vs STDP 后可塑兴奋性权重直方图（电导 µS、电流 nA；电流稠密 830 个可塑兴奋性突触中 830 个改变，电流稀疏 79,649 个中 69,112 个改变）。对应 STDP benchmark JSON 内嵌 `diagnostics` 数组（发放时间/神经元索引、初始/最终权重），`tests/test_network_stdp_diagnostics.py`（2 tests）校验电导/电流诊断数组与汇总计数/改变数/权重统计一致。
- **电流型网络 STDP 诊断图（2027-01-01 Round 17）**：`benchmarks/network_stdp_demo.py` 与 `benchmarks/network_stdp_sparse_demo.py` 输出的 JSON 增加 `connectivity.plastic_excitatory_synapses` 与 `diagnostics`（`bin_ms=10.0`、`n_neurons`、`duration_ms`、baseline/stdp 的 `time_ms`/`neurons`、`initial_exc_weights_nA`/`final_exc_weights_nA`，只含已连接可塑兴奋性边）；`benchmarks/plot_results.py` 的 `_plot_network_stdp_diagnostics` 按 `initial_exc_weights_*` 键自动选择 µS/nA 标签并绘制 4 张诊断图；`tests/test_network_stdp_diagnostics.py` 新增 `test_current_network_stdp_diagnostics_match_summaries`，共 2 个诊断一致性测试；总计 92 passed。Round 17 全量 `verify.ps1`：`92 passed in 13.25s` → `SPIKING_LAB_VERIFY: PASS`；干净重建 release：wheel 16,186 B / sdist 534,466 B；sdist 解压后 pytest 92 passed（12.51 s）；fresh `--system-site-packages` venv 安装 wheel 后从 site-packages 导入 0.1.0，`_simulate_stdp_dynamics` 与 `simulate_lif_network_stdp_sparse` 可调用，零学习幅值 smoke 返回 9 keys、CSR 权重 (15,15)、`weight_updates` 0.0、spikes 15。
- **电导 STDP 共享核心（2027-01-01 Round 15，`src/spiking_lab/plasticity.py`）**：`simulate_lif_network_conductance_stdp` 与 `simulate_lif_network_conductance_stdp_sparse` 的验证与采样后都调用 `_simulate_conductance_stdp_dynamics(weights, ...)`；同一 `initial_weights` 矩阵（dense `ndarray` vs `scipy.sparse.csr_matrix`）在零学习幅值与默认电导 STDP 参数下逐发放时间戳/神经元/计数/权重/初始权重/`weight_delta` 完全一致（CSR 路径的权重/初始/增量均为 CSR）。新增 `test_conductance_stdp_core_dense_and_csr_match_on_same_weights`；公开稠密函数与共享核心结果一致；Round 14 的 89 个测试全部回归通过，共 90 passed。限制（Round 15 时点）：当时共享仅覆盖电导型稠密/稀疏两条路径；Round 16 已将电流型两条也接入共享核心（见下条）。
- **电流型 STDP 共享核心（2027-01-01 Round 16，`src/spiking_lab/plasticity.py`）**：`simulate_lif_network_stdp` 与 `simulate_lif_network_stdp_sparse` 的验证与采样后都调用 `_simulate_stdp_dynamics(weights, ...)`；同一 `initial_weights` 矩阵（dense `ndarray` vs `csr_matrix`）在零学习幅值与默认电流 STDP 参数下逐发放时间戳/神经元/计数/权重/初始权重/`weight_delta`/`weight_updates` 完全一致（CSR 路径返回 CSR）。新增 `test_stdp_core_dense_and_csr_match_on_same_weights`（稠密 STDP 测试文件 7 tests）；Round 15 的 90 个测试全部回归通过，共 91 passed。Round 16 全量 `verify.ps1`：`91 passed in 13.76s` → `SPIKING_LAB_VERIFY: PASS`。干净重建 release：wheel 16,186 B / sdist 119,917 B；sdist 解压后 pytest 91 passed（14.61 s）；fresh `--system-site-packages` venv 安装 wheel 后从 venv site-packages 导入 0.1.0，`_simulate_stdp_dynamics` 与 `simulate_lif_network_stdp_sparse` 可调用，零学习幅值 smoke 返回 9 keys、CSR 权重 (15,15)、`weight_updates` 0.0、spikes 15。限制：仍为配对型指数痕迹，无 triplet/奖赏调制/结构/稳态可塑性。
- **一键发布验收脚本（2027-01-01 Round 18，`verify_release.py`）**：`py -3 verify_release.py` 自动完成 build `--no-isolation` wheel + sdist、解压 sdist 并运行其 pytest、创建 fresh `--system-site-packages` venv、`pip install --no-deps --no-index` 装 wheel，再跑零学习稀疏 STDP smoke 并校验模块来自 venv 的 site-packages；`--outdir` 可指定新目录，PASS 标记 `SPIKING_LAB_RELEASE_VERIFY: PASS`。`MANIFEST.in` 已包含 `verify_release.py`；新增 `tests/test_release_script.py` 2 个轻量测试（CLI help、唯一 wheel/sdist 检测），总测试 94 passed。Round 18 实跑：wheel 16,186 B / sdist 538,004 B；sdist 解压 pytest 94 passed（13.33 s）；venv wheel smoke 0.1.0、9 keys、CSR (30,30)、`weight_updates` 0.0、spikes 30。首次 smoke 把 15E+15I 网络的 shape/counts 错写成 15，断言失败后改为 30 并重跑通过。
- **稳态突触缩放（2027-01-01 Round 19，`src/spiking_lab/homeostasis.py`）**：`homeostatic_synaptic_scaling(weights, n_exc, target_mean, *, weight_min=0.0, weight_max=None)` 将已有正权兴奋性块（前 n_exc×n_exc、weight>0）乘性缩放到目标均值，保持零权与抑制块不变并做上下界限幅；dense ndarray 与 scipy CSR 输入返回同类型，CSR 在副本数据上修改并保留 indptr/indices；返回 `weights/scale/mean_before/mean_after/n_scaled/n_clipped`。算法引用 Turrigiano GG (2008) Cell 135(3):422-435（doi:10.1016/j.cell.2008.10.008）。`tests/test_homeostasis.py` 5 个测试覆盖 dense 均值恢复/零权与抑制不变、CSR 与 dense 结果一致且结构保持、裁剪与越界校验、非法参数，以及稀疏电流网络 STDP 后缩放回初始均值。演示 `benchmarks/homeostasis_demo.py` → `benchmarks/results/homeostasis_demo.json`：663 个 E→E 连接均值 0.10000 → 0.10110 nA（+1.10%）→ 缩放后 0.10000 nA，scale=0.98910，0 裁剪，全部 checks=true。`verify.ps1` 13.78s PASS；Round 19 干净重建 release：wheel 17,796 B / sdist 544,047 B；sdist 解压 pytest 99 passed（16.15 s）；fresh venv wheel smoke 0.1.0、9 keys、CSR (30,30)、weight_updates 0.0、spikes 30。Tests: 99 pytest tests.
- **在线稳态突触缩放（2027-01-01 Round 20，`src/spiking_lab/plasticity.py`）**：电流型稠密/稀疏 STDP 公开接口新增可选参数 `homeostasis_interval: float | None = None, homeostasis_target_mean: float | None = None`（必须成对设置，interval 须为 dt 的整数倍且 >0；target 须有限、>0 且 ∈[w_min,w_max]），采样前调用 `_validate_homeostasis_goal(...)`，由共享核心 `_simulate_stdp_dynamics` 在每个 `homeostasis_interval`（按步数取整）末、该步 STDP 更新之后调用 `homeostatic_synaptic_scaling(weights, n_exc, target, weight_min=w_min, weight_max=w_max)` 缩放已有正权 E→E 块（E→I/抑制不动、零权不新建、CSR 结构保持），从下一步起影响传递；禁用时事件为空、行为与之前逐位一致。`weight_updates` 仅统计 STDP 改变的边。返回 dict 新增第 10 个 key `homeostasis_events`（列表，每条含 `time_ms/step/mean_before/mean_after/scale/n_scaled/n_clipped`）。`verify_release.py` smoke 的期望 keys 同步为 10 并断言 `homeostasis_events == []`。新增 `tests/test_homeostasis_online.py` 15 个测试（禁用同行为、周期事件与连接模式/界限保持、同矩阵 dense vs CSR 一致、子阈值微测试、9 个非法参数、长程漂移控制 600 ms free 6 事件 vs 受控均值≈0.1）。演示 `benchmarks/homeostasis_online_demo.py` → `benchmarks/results/homeostasis_online_demo.json`：80E+20I，3000 ms，seed=0，a+=0.02/a-=0.01，interval=100 ms，target=0.1 nA；无控制 final E→E 正权均值 0.10000→0.93809 nA（+838.09%，52.64% 顶到 w_max=1.0，16336 发放/54.45 Hz）；受控每 100 ms 缩放一次（共 30 事件），终值正权均值 0.10000（drift 0.0%）、max 0.4668、0 条顶到 w_max、6349 发放/21.16 Hz，全部 checks=true。参考 Turrigiano 2008 同上。限制：仅电流型稠密/稀疏接入，电导型未接入；按步取整的周期边界只允许整数步。全量 `verify.ps1`：`114 passed in 12.54s` PASS；Round 20 干净重建 release：wheel 18,835 B / sdist 551,878 B；sdist 解压 pytest 114 passed（11.27 s）；fresh venv wheel smoke 0.1.0、10 keys（`homeostasis_events == []`）、CSR (30,30)、weight_updates 0.0、spikes 30，`SPIKING_LAB_RELEASE_VERIFY: PASS`。Tests: 114 pytest tests.
- **电导型在线稳态突触缩放（2027-01-01 Round 21，`src/spiking_lab/plasticity.py`）**：电导型稠密/稀疏 STDP 公开接口 `simulate_lif_network_conductance_stdp` / `simulate_lif_network_conductance_stdp_sparse` 同样新增成对可选参数 `homeostasis_interval: float | None = None, homeostasis_target_mean: float | None = None`（校验复用 `_validate_homeostasis_goal`），由共享核心 `_simulate_conductance_stdp_dynamics` 在每个周期末（该步 STDP 更新之后、下一步传递之前）调用 `homeostatic_synaptic_scaling(weights, n_exc, target, weight_min=w_min, weight_max=w_max)` 缩放已有正权 E→E 峰电导（µS；零权不新建、E→I/抑制行不动、CSR 结构保持）；禁用时行为与之前逐位一致，`weight_updates` 仍只统计 STDP 改变的边。返回 dict 新增第 10 个 key `homeostasis_events`（`time_ms/step/mean_before/mean_after/scale/n_scaled/n_clipped`）。`verify_release.py` smoke 增加电导稀疏在线稳态断言（25/50 ms 两事件、均值 0.02 µS、CSR (30,30)、0 STDP 更新）。新增 `tests/test_homeostasis_online_conductance.py` 16 个测试（禁用同行为、稠密/稀疏公开包装周期事件与掩码/界限保持、同矩阵核心 dense/CSR 等价、无发放子阈值微测试、9 个非法参数、target<w_min、600 ms 长程漂移控制）。演示 `benchmarks/homeostasis_online_conductance_demo.py` → `benchmarks/results/homeostasis_online_conductance_demo.json`：80E+20I 稠密电导，3000 ms，seed=0，a+=0.005/a-=0.0025 µS，interval=100 ms，target=0.01 µS；无控制 E→E 正权均值 0.01000→0.05746 µS（+474.65%，31.07% 顶到 w_max=0.1 µS，90174 发放/300.58 Hz、782 weight_updates）；受控 30 事件后正权均值 0.01000 µS（drift 0.0%）、max 0.02835、0 条顶到 w_max、1 条被压到 0、69325 发放/231.08 Hz、779 weight_updates，全部 6 个 checks=true。参考 Turrigiano 2008 同上。限制：只做乘性权重缩放、不含突触标记/钙依赖类同稳态可塑性；任务学习未接入。全量 `verify.ps1`：`130 passed in 15.77s` PASS；Round 21 干净重建 release（`--outdir tmp/r21-release-verify-2`）：wheel 18,886 B / sdist 556,384 B；sdist 解压 pytest 130 passed（16.83 s）；fresh venv wheel smoke 0.1.0、10 keys（`homeostasis_events == []`）、CSR (30,30)、weight_updates 0.0、spikes 30、conductance_events 2、conductance_mean_after_uS 0.02，`SPIKING_LAB_RELEASE_VERIFY: PASS`。Tests: 130 pytest tests.
- **三脉冲 STDP（2027-01-01 Round 22，`src/spiking_lab/plasticity.py`）**：电流型稠密/稀疏 `simulate_lif_network_stdp(_sparse)` 新增成对可选参数 `a3_plus: float | None = None`、`a3_minus: float | None = None`（必须成对给出、有限非负）与 `tau_plus_triplet: float = 101.0`、`tau_minus_triplet: float = 110.0` ms（有限正）；在配对项之外，后脉冲触发 `+r1·(A2+ + A3+·o2)`、前脉冲触发 `−o1·(A2− + A3−·r2)`，`r2`/`o2` 为慢速 pre/post 指数痕迹，all-to-all 全对（非最近邻）。规则参考 Pfister & Gerstner (2006) J Neurosci 26(38):9673-9682, doi:10.1523/JNEUROSCI.1425-06.2006；默认值取 NEST `stdp_triplet_synapse`。禁用时与配对版逐位一致，电导型网络仍仅配对型；每侧都是先算权重更新再更新痕迹。新增 `tests/test_triplet_stdp.py` 24 个测试（稠密/稀疏禁用与零幅值等价、9 类非法参数、单侧项方向、慢痕迹贡献、稠密/稀疏 triplet-vs-pair、同矩阵 dense-CSR 等价、空连接、与在线稳态同用）；演示 `benchmarks/triplet_stdp_demo.py` → `benchmarks/results/triplet_stdp_demo.json`：80E+20I 电流型，300 ms，seed=0，a+=0.01/a-=0.0105，a3+=0.0062/a3-=0.00023，i_bg=1.1–1.6 五档，E→E 已有连接平均 |Δw| 的 triplet/pair 比值 1.38→1.67→2.05→2.78→4.94 单调升，triplet 平均 E→E Δw 全为正（0.00926→0.12278 nA），权重有界有限、结构零权与抑制行保持、稀疏 CSR 检查在内，8 个 checks 全 true。全量 `verify.ps1`：`154 passed in 19.45s` PASS；Round 22 干净重建 release（`--outdir tmp/r22-release-verify-1`）：wheel 19,886 B / sdist 565,301 B；sdist 解压 pytest 154 passed（21.31 s）；fresh venv wheel smoke 0.1.0、10 keys、CSR (30,30)、weight_updates 0.0、spikes 30、conductance_events 2、conductance_mean_after_uS 0.02，`SPIKING_LAB_RELEASE_VERIFY: PASS`。Tests: 154 pytest tests.
- **电导型三脉冲 STDP（2027-01-01 Round 23，`src/spiking_lab/plasticity.py`）**：电导型稠密/稀疏 `simulate_lif_network_conductance_stdp(_sparse)` 与共享核心 `_simulate_conductance_stdp_dynamics` 新增同样四个可选参数 `a3_plus: float | None = None`、`a3_minus: float | None = None`、`tau_plus_triplet: float = 101.0`、`tau_minus_triplet: float = 110.0` ms（校验同电流型，复用 `_validate_triplet_params`）；规则与电流型完全一致（后脉冲 `+r1·(A2+ + A3+·o2)`、前脉冲 `−o1·(A2− + A3−·r2)`，all-to-all 慢速痕迹 r2/o2，Pfister & Gerstner 2006），权重单位 µS（默认 a+=0.001/a-=0.00105、w∈[0,0.1] µS）；禁用或零幅值时与配对版逐位一致，每侧仍是先算权重更新再更新痕迹。新增 `tests/test_triplet_stdp_conductance.py` 24 个测试（稠密/稀疏禁用与零幅值等价、10 类非法参数、单侧项方向、慢痕迹贡献、triplet-vs-pair、同矩阵 dense-CSR 等价、稀疏结构保持、空连接、与在线稳态同用）；演示 `benchmarks/triplet_stdp_conductance_demo.py` → `benchmarks/results/triplet_stdp_conductance_demo.json`：80E+20I 稠密电导，300 ms，seed=0，a+=0.001/a-=0.00105 µS，a3+=6.2e-05/a3-=2.3e-06，i_bg=1.1–1.6 五档；E→E 已有连接平均 |Δw| 的 triplet/pair 比值 1.30→1.35→1.68→2.54→5.25 单调升，triplet 平均 E→E Δw 全为正（0.00077→0.00756 µS）、triplet 最大权重 0.07486 µS、0 条顶到 w_max=0.1 µS、结构零权与抑制行保持、稀疏 CSR 检查在内，8 个 checks 全 true。全量 `verify.ps1`：`178 passed in 16.90s` PASS；Round 23 干净重建 release（`--outdir tmp/r23-release-verify-1`）：wheel 19,990 B / sdist 570,722 B；sdist 解压 pytest 178 passed（17.42 s）；fresh venv wheel smoke 0.1.0、10 keys、CSR (30,30)、weight_updates 0.0、spikes 30、conductance_events 2、conductance_mean_after_uS 0.02，`SPIKING_LAB_RELEASE_VERIFY: PASS`。Tests: 178 pytest tests.
- **奖赏调制三因子 STDP（2027-01-01 Round 24，`src/spiking_lab/plasticity.py`）**：电流型稠密/稀疏 `simulate_lif_network_stdp(_sparse)` 与共享核心 `_simulate_stdp_dynamics` 新增可选参数 `dopamine_times=None`（[0, duration) 内的多巴胺释放时刻序列，按最近 dt 步取整）、`dopamine_amount: float = 0.01`（有限 >0）、`dopamine_baseline: float = 0.0`（有限 ≥0）、`dopamine_tau: float = 200.0` ms、`eligibility_tau: float = 1000.0` ms（有限 >0）。`dopamine_times=None` 时与直接配对/三脉冲 STDP 逐位一致；启用时配对/三脉冲 STDP 增量先累积到 per-edge 资格痕迹 c（按 eligibility_tau 指数衰减，不再直接改权重），全局多巴胺 n 每次释放 +dopamine_amount 并按 dopamine_tau 衰减，每步区间内权重按 `dw/dt = c · (n − dopamine_baseline)` 用区间起点 c、n 解析积分（c、n 随后衰减）后限幅，E→E 已有连接结构/抑制行保持、CSR 结构保持。新增 `tests/test_reward_stdp.py` 22 个测试；演示 `benchmarks/reward_stdp_demo.py` → `benchmarks/results/reward_stdp_demo.json`：80E+20I 电流型，300 ms，seed=0，a+=0.01/a-=0.0105，i_bg=1.2：直接配对平均 |Δw|=0.01910 nA（620 发放，830 权变更）；`dopamine_times=[]` 门控时与静态基线一致（613 发放，0 权变更）；release=100 ms、amount=0.01、baseline=0 时平均 |Δw|=0.01441 nA（615 发放）；释放时刻 0/50/100/200/290 ms 五档平均 |Δw|=0.00936→0.01204→0.01441→0.01173→0.00156 nA；amount 0.001/0.005/0.01/0.02/0.05 五档 0.00144→0.00717→0.01441→0.02898→0.06832 nA 单调增；baseline 0/0.005/0.01/0.02 四档 mean Δw=+0.000165→−0.000045→−0.000190→−0.000424 nA 单调降；叠加 triplet（a3+=0.0062/a3-=0.00023、tau=101/110 ms）时平均 |Δw|=0.02022 nA、mean Δw=0.00988 nA；稀疏 CSR 检查在 JSON，14 个 checks 全 true。全量 `verify.ps1`：`200 passed in 18.92s` PASS；Round 24 干净重建 release（`--outdir tmp/r24-release-verify-1`）：wheel 21,458 B / sdist 583,618 B；sdist 解压 pytest 200 passed（18.55 s）；fresh venv wheel smoke 0.1.0、10 keys、CSR (30,30)、weight_updates 0.0、spikes 30、conductance_events 2、conductance_mean_after_uS 0.02，`SPIKING_LAB_RELEASE_VERIFY: PASS`。Tests: 200 pytest tests.

## 原则

- 固定种子；每个结果附复现命令 + PASS 输出 + 链接（无外链不算进 D 台账）。
- 只允许 1 个旗舰，直到 gate2 达成。
- 安全取证/渗透受授权约束；不代审批。

- 模型卡：`docs/model-card.md`
- 文章：`docs/article-01-spiking-models.md`、`docs/article-02-brian2-fix-campaign.md`
- 讲稿：`docs/talk-hh-izhikevich-10min.md`
- 讲稿演示（10 页离线单文件，方向键翻页、N 显示讲稿、可打印为 PDF）：`talk/hh-izhikevich-10min.html`（PDF：`docs/talk-hh-izhikevich-10min.pdf`，10 页）
- 数值稳定性 notebook：`notebooks/06-numerical-stability.ipynb`
- 网络 notebook：`notebooks/07-balanced-network.ipynb`
