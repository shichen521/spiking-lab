# Model Card — spiking-lab v0.1.0

## 1. 模型范围
- **LIF**（Euler，dt=0.1 ms，tau_m=20 ms，v_rest=-65 mV，v_reset=-70 mV，v_th=-55 mV，R_m=10 MOhm，t_ref=2 ms）。
- **Izhikevich**（Euler，dt=0.1 ms，a=0.02, b=0.2, c=-65, d=8）。
- **AdEx**（Euler，dt=0.1 ms，C=281 pF, g_L=30 nS, E_L=-70.6 mV, V_T=-50.4 mV, Δ_T=2 mV, τ_w=144 ms, a=4 nS, b=80.5 pA；b=0 vs b=80.5 pA 在 700 pA 下 30 vs 9 spikes）。
- **Hodgkin–Huxley**（RK4，dt=0.01 ms，classic 参数 gNa=120, gK=36, gL=0.3, ENa=50, EK=-77, EL=-54.3 mV）。
- 学习规则：成对 STDP（A+=0.01, A-=0.0105, tau+=tau-=20 ms）与向量化多突触版本。
- 玩具任务：单神经元关联任务（cue A 后奖励），验证 STDP 可塑权重。
- 网络：80E+20I 随机连接 LIF 网络（当前突触电流、指数衰减 `tau_syn=5 ms`）与分析模块；2027-01-01 新增 `simulate_lif_network_sparse`（CSR 稀疏连接，出度 ~ Binomial(N, p) 后均匀选互异目标，内存 O(synapses)；与稠密版共用同一动力学循环）。
- 电导突触网络（2027-01-01）：`simulate_lif_network_conductance` / `_sparse`（µS 单位指数衰减电导 + 反转电位：`E_exc=0 mV`、`E_inh=-80 mV`、`tau_exc=5 ms`、`tau_inh=10 ms`、默认 `g_exc=0.01 µS`、`g_inh=0.05 µS`；稠密/稀疏共用 `_simulate_conductance_dynamics`）。
- 网络级可塑性（2027-01-01）：`spiking_lab.plasticity.simulate_lif_network_stdp`（稠密）与 `simulate_lif_network_stdp_sparse`（CSR 稀疏）在电流型 LIF 网络上做在线配对型 STDP（pre/post 指数痕迹，`a_plus=0.01`、`a_minus=0.0105`、`tau_plus=tau_minus=20 ms`、`w∈[0,1] nA`；仅已有正权兴奋性连接可塑，抑制固定、不新建连接，零学习幅值时分别与 `simulate_lif_network` / `simulate_lif_network_sparse` 完全一致；稀疏版返回 CSR 的 `weights`/`initial_weights`/`weight_delta`）。两条电流型路径的验证与采样后共用 `_simulate_stdp_dynamics(weights, ...)`（Round 16）：同一权重矩阵 dense `ndarray` 与 CSR 在零学习幅值/默认参数下逐发放、权重与 `weight_updates` 一致，CSR 返回 CSR。`simulate_lif_network_conductance_stdp` 再把同一在线配对型 STDP 规则接入稠密电导型 LIF 网络（µS 权重；默认 `a_plus=0.001 µS`、`a_minus=0.00105 µS`、`tau_plus=tau_minus=20 ms`、`w∈[0,0.1] µS`；仅已有正权兴奋性连接可塑，抑制固定、不新建连接、限幅有效；零学习幅值时与 `simulate_lif_network_conductance` 逐发放/逐权重/`v_final` 完全一致）。`simulate_lif_network_conductance_stdp_sparse` 为稀疏 CSR 电导版（返回 CSR `weights`/`initial_weights`/`weight_delta`，零学习幅值时与 `simulate_lif_network_conductance_sparse` 逐发放/逐权重/`v_final` 完全一致）。
- 稳态可塑性（2027-01-01 Round 19）：`spiking_lab.homeostasis.homeostatic_synaptic_scaling(weights, n_exc, target_mean, *, weight_min=0.0, weight_max=None)` 对前 `n_exc × n_exc` 已兴奋性块中权重为正的突触做乘性缩放，使均值达到 `target_mean`；零权重（未连接）与抑制块保持不变，缩放后按 `[weight_min, weight_max]` 限幅。支持 dense `ndarray` 与 `scipy.sparse` CSR 输入并返回同类型（CSR 保留 `indptr/indices`）；返回 `weights`、`scale`、`mean_before`、`mean_after`、`n_scaled`、`n_clipped`。参考 Turrigiano GG (2008) The self-tuning neuron: synaptic scaling of excitatory synapses. Cell 135(3):422-435, doi:10.1016/j.cell.2008.10.008。这是离线权重缩放后处理，尚未接入 STDP 在线仿真循环。

## 2. 可复现性与验证
- 固定随机种子；notebook 代码单元格由 pytest 执行（9 个 notebook）；测试 99 passed（2027-01-01 更新；含网络/分析边界、非法参数回归、文档数字一致性校验、5 个稀疏网络测试、5 个电导网络测试 + 1 个电导 Brian2 跨校验、7 个稠密电流（含共享核心同矩阵稠密/CSR 等价）+ 5 个稀疏电流 + 6 个电导（含共享核心同矩阵稠密/CSR 等价）+ 5 个稀疏电导网络级 STDP 测试，2 个网络 STDP 诊断数据一致性测试（电导/电流），2 个发布验收脚本测试，以及 5 个稳态突触缩放测试）。
- 一键验收 `verify.ps1`：依次探测能 `import numpy, pytest` 的解释器（`python` → `py -3` → `python3`，可用 `-Python <exe>` 显式指定）；2027-01-01 在 Windows PowerShell 5.1 实跑：`99 passed in 13.78s` → `SPIKING_LAB_VERIFY: PASS`（本机 `python` 缺依赖时自动回退 `py -3`）。
- 与 Brian2 2.11.0 交叉验证：
  - LIF 轨迹 max |Δv| = 1.35e-13 mV，脉冲数一致（7/7）；
  - Izhikevich max |Δv| = 4.92e-12 mV、max |Δu| = 1.07e-14，脉冲数一致（10/10）；
  - HH max |Δv| = 8.52e-13 mV，脉冲数一致（7/7，Brian2 无复位仅取上升沿）；
  - AdEx max |Δv| = 2.77e-10 mV，max |Δw| = 1.02e-12 pA，脉冲数一致（5/5）；
  - STDP 单对 +10/−10 ms 与 Brian2 一致（Δw=+0.0060653 / −0.0063686）；
  - 网络级（2027-01-01 新增）：80E+20I LIF 网络（300 ms, seed 0）613/613 发放逐神经元时间戳一致，最大差 5.68e-14 ms，逐神经元计数一致；
  - 网络统计指标（2027-01-01 新增，`benchmarks/compare_brian2_network_stats.py`）：同一网络 10 ms 分箱，平均发放率 20.4333 Hz、30 箱群体率直方图、逐神经元 Fano（均值 0.7957）、逐神经元 ISI CV（99 个 ≥3 发放神经元，均值 0.0532）；两端最大绝对差：平均率/直方图/Fano 为 0，ISI CV 为 6.38e-16（阈值 1e-9）。
  - 稀疏网络（2027-01-01 新增，`benchmarks/network_sparse_scaling.py`）：同一权重矩阵下稀疏/稠密动力学逐发放一致（测试断言时间戳/计数相同、v_final 差 0）；100 ms 基准 dense N=1000 权重存储 8,000,000 B（0.155 s，1803 发放），sparse N=10,000（p=0.02）nnz=1,999,379、存储 24,032,552 B（3.361 s，14,260 发放；耗时机依赖）。
  - 电导突触网络（2027-01-01 新增，`benchmarks/compare_brian2_conductance.py`）：80E+20I、300 ms、seed=0 下本机 753 发放，与 Brian2 2.11.0 753/753 逐神经元时间戳一致（最大差 5.68e-14 ms），逐神经元计数一致；同权重稠密/稀疏逐发放一致（测试断言）。40E+10I 200 ms 方向性检验：基准 187、无抑制 343、无兴奋 135 发放。
  - 在线网络级 STDP（2027-01-01 新增，`benchmarks/network_stdp_demo.py`）：80E+20I、300 ms、seed=0 下基线 613 发放（20.43 Hz）→ STDP 620 发放（20.67 Hz）；830 个已有兴奋性突触改变（441 增强 / 389 减弱，max|Δw|=0.06290 nA，sum Δw=1.1039 nA）；抑制权重不变、无新连接、权重限幅有效。
  - 稀疏在线网络级 STDP（2027-01-01 新增，`benchmarks/network_stdp_sparse_demo.py`）：800E+200I、p=0.1、100 ms、seed=0，存储 99,439 个突触；基线 1,664 发放（16.64 Hz）→ STDP 1,662 发放（16.62 Hz）；69,112 个已有兴奋性突触改变（35,048 增强 / 34,064 减弱，max|Δw|=0.01987 nA，sum Δw=1.3643 nA）；抑制权重不变、无新连接、权重限幅有效；返回权重均为 CSR。
  - 电导型在线网络级 STDP（2027-01-01 新增，`benchmarks/network_conductance_stdp_demo.py`）：80E+20I、300 ms、seed=0，存储 1,033 个突触（830 个可塑兴奋性突触）；基线 753 发放（25.10 Hz）→ STDP 777 发放（25.90 Hz）；820 个已有兴奋性突触改变（485 增强 / 335 减弱，max|Δw|=0.007635 µS，sum Δw=0.31893 µS）；抑制权重不变、无新连接、权重限幅有效、`weight_delta` 一致；零学习幅值时与 `simulate_lif_network_conductance` 逐发放/逐权重/`v_final` 一致（测试断言）。
  - 稀疏电导型在线网络级 STDP（2027-01-01 新增，`benchmarks/network_conductance_stdp_sparse_demo.py`）：80E+20I、300 ms、seed=0，存储 1,052 个突触（813 个可塑兴奋性突触）；基线 558 发放（18.60 Hz）→ STDP 559 发放（18.63 Hz）；751 个已有兴奋性突触改变（464 增强 / 287 减弱，max|Δw|=0.007823 µS，sum Δw=0.21747 µS）；抑制权重不变、无新连接、权重限幅有效、`weight_delta` 一致；返回 CSR，零学习幅值时与 `simulate_lif_network_conductance_sparse` 逐发放/逐权重/`v_final` 一致（测试断言）。
  - 网络 STDP 诊断图（2027-01-01 新增，`benchmarks/plot_results.py`）：`docs/images/network_conductance_stdp_diagnostics.png`、`docs/images/network_conductance_stdp_sparse_diagnostics.png`、`docs/images/network_stdp_diagnostics.png` 与 `docs/images/network_stdp_sparse_diagnostics.png`，每个网络 2×2 面板：baseline/STDP 发放栅格、10 ms 群体发放率直方图（Hz）、初始 vs STDP 后可塑兴奋性权重直方图（电导 µS、电流 nA，按数组键自动标注）；四份 STDP benchmark JSON 内嵌 `diagnostics` 数组供重绘，`tests/test_network_stdp_diagnostics.py` 的 2 个测试校验电导/电流数组与汇总计数/改变数/权重统计一致。
  - 电导 STDP 共享核心（2027-01-01 Round 15 新增）：`simulate_lif_network_conductance_stdp` 与 `simulate_lif_network_conductance_stdp_sparse` 共用 `_simulate_conductance_stdp_dynamics(weights, ...)`；同一权重矩阵 dense `ndarray` 与 CSR 在零学习幅值和默认学习幅值下逐发放/权重/计数一致（CSR 返回 CSR）；新增 `test_conductance_stdp_core_dense_and_csr_match_on_same_weights`，89 个既有测试全部回归通过，总计 90 passed。
  - 电流 STDP 共享核心（2027-01-01 Round 16 新增）：`simulate_lif_network_stdp` 与 `simulate_lif_network_stdp_sparse` 共用 `_simulate_stdp_dynamics(weights, ...)`；同一权重矩阵 dense `ndarray` 与 CSR 在零学习幅值和默认学习幅值下逐发放/权重/计数/`weight_updates` 一致（CSR 返回 CSR）；新增 `test_stdp_core_dense_and_csr_match_on_same_weights`，90 个既有测试全部回归通过，总计 91 passed。全量 `verify.ps1`：`91 passed in 13.76s` PASS；Round 16 干净重建 release：wheel 16,186 B / sdist 119,917 B；sdist 解压 pytest 91 passed（14.61 s）；fresh `--system-site-packages` venv 装 wheel 后从 site-packages 导入 0.1.0，共享核心与稀疏接口可调用，零学习幅值 smoke 返回 9 keys、CSR 权重 (15,15)、`weight_updates` 0.0、spikes 15。
  - 电流 STDP 诊断图（2027-01-01 Round 17 新增）：`benchmarks/network_stdp_demo.py` 与 `benchmarks/network_stdp_sparse_demo.py` 的 JSON 增加 `connectivity.plastic_excitatory_synapses` 与 `diagnostics`（baseline/stdp 发放时间与神经元、初始/最终已连接可塑兴奋性权重 nA、`bin_ms=10.0`、`n_neurons`、`duration_ms`；稠密 830 个可塑兴奋性突触、稀疏 CSR 79,649 个）；`benchmarks/plot_results.py` 自动选用 µS/nA 标注并生成 `docs/images/network_stdp_diagnostics.png` 与 `docs/images/network_stdp_sparse_diagnostics.png`；`tests/test_network_stdp_diagnostics.py` 新增 `test_current_network_stdp_diagnostics_match_summaries`（该文件共 2 tests）。全量 `verify.ps1`：`92 passed in 13.25s` PASS；Round 17 干净重建 release：wheel 16,186 B / sdist 534,466 B；sdist 解压 pytest 92 passed（12.51 s）；fresh `--system-site-packages` venv 装 wheel 后从 site-packages 导入 0.1.0，共享核心与稀疏接口可调用，零学习幅值 smoke 返回 9 keys、CSR 权重 (15,15)、`weight_updates` 0.0、spikes 15。
  - 一键发布验收脚本（2027-01-01 Round 18 新增，`verify_release.py`）：自动构建 wheel + sdist（`--no-isolation`）、解压 sdist 运行 pytest、创建 fresh `--system-site-packages` venv 安装 wheel（`--no-deps --no-index`）并运行零学习稀疏 STDP smoke，校验导入模块位于 venv site-packages；`--outdir` 可指定新输出目录，成功标记 `SPIKING_LAB_RELEASE_VERIFY: PASS`；`MANIFEST.in` 包含脚本；`tests/test_release_script.py` 2 个测试（CLI help、唯一 wheel/sdist 检测）。Round 18 实跑：wheel 16,186 B / sdist 538,004 B；sdist 解压 pytest 94 passed（13.33 s）；fresh venv wheel smoke 返 0.1.0、9 keys、CSR (30,30)、`weight_updates` 0.0、spikes 30（首次错误断言 shape/counts=15 修复后重跑通过）。
  - 稳态突触缩放（2027-01-01 Round 19 新增，`src/spiking_lab/homeostasis.py`）：5 个测试覆盖 dense 目标均值恢复/零权与抑制不变、CSR 同结果且结构保持、限幅与裁剪计数、非法参数、稀疏电流网络 STDP 后缩放回初始均值。演示 `benchmarks/homeostasis_demo.py` → `benchmarks/results/homeostasis_demo.json`：稠密电流 80E+20I（300 ms，seed=0，613→620 发放）上 663 个 E→E 已连接权重均值 0.10000 → 0.10110 nA（+1.10%），scale=0.98910 后回到 0.10000 nA，0 裁剪，零权/抑制/连接模式不变，限幅 [0,1] 有效。全量 `verify.ps1`：`99 passed in 13.78s` PASS；Round 19 干净重建 release：wheel 17,796 B / sdist 544,047 B；sdist 解压 pytest 99 passed（16.15 s）；fresh venv wheel smoke 0.1.0、9 keys、CSR (30,30)、weight_updates 0.0、spikes 30。
- 解析与收敛：
  - LIF f-I 相对误差 <1%（`benchmarks/results/lif_analytic.json`）；
  - HH RK4 dt 减半误差 2.27e-5 → 8.00e-9 mV，观测阶 3.68/3.86/3.94（`benchmarks/results/dt_convergence.json`）。

## 3. 已知限制
- 未实现全量 SNN 训练框架（无 surrogate gradient / GPU）；
- 网络级 STDP 覆盖稠密/稀疏 CSR 电流型 LIF 与稠密/稀疏 CSR 电导型 LIF 网络的已有兴奋性连接（配对型指数痕迹，无 triplet/奖赏调制/结构可塑性；稳态可塑性目前仅提供离线乘性权重缩放 `homeostasis.py`，尚未耦合进在线 STDP 循环），且仅支持 LIF 点神经元与指数电导（无 NMDA/突触短时程可塑性），N=10,000 基准是本机 CPU 上的一步，离 WBE 规模（数十亿神经元）仍远；电流型与电导型的稠密/稀疏 STDP 均已共享动力学核心（`_simulate_stdp_dynamics` / `_simulate_conductance_stdp_dynamics`）；
- HH 模型在 I=10 nA 下 dt=0.1 ms 数值溢出，默认 dt=0.01 ms；
- STDP 的网络级基准目前只验证固定随机连接上的权重变化与限制条件，尚未接入任务学习或结构可塑性；
- 诊断图中的权重直方图只包含已连接的可塑兴奋性突触；汇总 `min_exc_weight_uS` 在完整 `n_exc × n_exc` 兴奋性矩阵（含未连接零项）上取值，两者口径不同（测试中已注明）；
- 已于 2026-12-26 公开推送 GitHub（https://github.com/shichen521/spiking-lab，CI 通过）；外部反馈仍待收集。

## 4. 使用与引用
- 安装：`pip install -e .`；验证：`powershell -File verify.ps1`；
- 文档：`README.md`、`docs/article-01-spiking-models.md`、`docs/talk-hh-izhikevich-10min.md`、`docs/article-02-brian2-fix-campaign.md`、`notebooks/06-numerical-stability.ipynb`。
