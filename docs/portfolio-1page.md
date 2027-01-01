# spiking-lab — 1 页作品集（v0.1.0）

**一句话**：一个可复现、可教学、带测试的脉冲神经网络建模套件：LIF / Izhikevich / AdEx / Hodgkin–Huxley + STDP + 稳态突触缩放，9 个中文 notebook，178 个 pytest 测试（含 notebook 代码单元执行、解析 f-I 与 HH dt 收敛断言、网络/分析边界回归、稀疏 CSR 网络等价与规模测试、电导突触网络等价/方向/Brian2 跨校验、稠密/稀疏/电导/稀疏电导在线网络级 STDP 等价/方向/限幅测试、电流型与电导 STDP 共享核心稠密/CSR 同矩阵等价测试、稳态突触缩放 dense/CSR 等价与 STDP 后均值恢复测试、在线稳态缩放 15 测试（周期事件/边界/同矩阵 dense-CSR 等价/非法参数/长程漂移控制）、电导在线稳态缩放 16 测试（周期事件/掩码与界限/同矩阵 dense-CSR 等价/非法参数/长程漂移控制）、三脉冲 STDP 24 测试（默认/零幅值等价、非法参数、稠密/稀疏单侧项、慢痕迹方向、dense-CSR 同矩阵、结构保持、与在线稳态同用）、电导三脉冲 STDP 24 测试（默认/零幅值等价、非法参数、稠密/稀疏单侧项、慢痕迹方向、dense-CSR 同矩阵、结构保持、与在线稳态同用）、文档数字一致性校验、网络 STDP 诊断图数据一致性校验、一键发布验收脚本测试），固定随机种子；LIF / Izhikevich / HH / AdEx / STDP 均已与 Brian2 2.11.0 对齐（最大差 1.35e-13 / 4.92e-12 / 8.52e-13 / 2.77e-10 mV，STDP 差 0），80E+20I LIF 网络与 Brian2 的 613/613 发放逐神经元时间戳一致（差 5.68e-14 ms），网络统计指标（平均率/群体直方图/Fano/ISI CV）两端最大差 ≤6.4e-16；稀疏 CSR 网络在 N=10,000（p=0.02）上 100 ms 仿真 14,260 发放、权重存储 24 MB；电导突触网络（µS 指数电导 + 反转电位）80E+20I 753/753 发放与 Brian2 逐时间戳一致；稠密与稀疏 CSR 电流型 LIF 网络及稠密/稀疏电导型 LIF 网络均接入在线配对型 STDP（稠密 830 个、稀疏 69,112 个、电导 820 个、稀疏电导 751 个已有兴奋性突触改变，抑制不变、无新连接、限幅有效；稀疏电导基线 558 → STDP 559 发放）；配套网络 STDP 诊断图（栅格/群体率/权重分布）与可复现 JSON 诊断数组；稳态突触缩放（dense/CSR）在 STDP 后把 E→E 连接均值恢复回初始水平；Round 20 把周期稳态缩放接入电流型稠密/稀疏在线 STDP 循环（3000 ms 演示：无控制 E→E 正权均值 +838.09%、52.64% 顶到 w_max=1.0，受控 30 事件后均值回到 0.10000 nA、0 条顶到上限、发放 16336→6349）；Round 21 把周期稳态缩放接入电导型稠密/稀疏在线 STDP 循环（3000 ms 演示：无控制 E→E 正权均值 +474.65%、31.07% 顶到 w_max=0.1 µS，受控 30 事件后均值回到 0.01000 µS、0 条顶到上限、发放 90174→69325）；Round 22 为电流型稠密/稀疏网络 STDP 增加可选 all-to-all 三脉冲项（A3+=0.0062、A3-=0.00023、tau=101/110 ms）：i_bg=1.1–1.6 五档驱动下 triplet/pair 的 E→E 平均 |Δw| 比值 1.38→1.67→2.05→2.78→4.94 单调上升，权重有界、结构零权与抑制保持，8 个 checks 全 true；Round 23 把同一可选三脉冲项接入电导型稠密/稀疏网络 STDP（A3+=6.2e-05、A3-=2.3e-06、tau=101/110 ms）：i_bg=1.1–1.6 五档驱动下 triplet/pair 的 E→E 平均 |Δw| 比值 1.30→1.35→1.68→2.54→5.25 单调上升，triplet 平均 Δw 全为正（0.00077→0.00756 µS）、0 条顶到 w_max=0.1 µS、结构零权与抑制保持，8 个 checks 全 true。

## 解决什么问题

学计算神经/SNN 时最常见的坑是「模型跑出来了但不可复现、参数和代码散落」。spiking-lab 把三个经典单神经元模型与 STDP 放进一个固定结构：同一套 `simulate_*` 接口、固定种子、JSON 结果、pytest + `verify.ps1` 一键验收；中文 notebook 从公式讲到结果。

## 可验证数字（本机实跑，2026-12-26；2027-01-01 更新：178 tests + 网络级校验、边界回归、稀疏/电导网络、在线 STDP、诊断图、STDP 共享核心、发布验收脚本、稳态突触缩放、在线稳态缩放与电流型/电导型三脉冲 STDP Round 20–23）

| 项 | 结果 |
|---|---|
| 测试 | `python -m pytest tests -q` → 178 passed（9 个 notebook 代码单元执行、解析 f-I、HH dt 收敛、8 路 Brian2 交叉验证、网络/分析边界与非法参数回归、稀疏 CSR 网络等价/种子/规模测试、电导网络等价/方向/种子测试、稠密 7 + 稀疏 5 + 电导 6 + 稀疏电导 5 在线 STDP 基线等价/限幅/确定性/参数测试（稠密 7/电导 6 含共享核心稠密/CSR 同矩阵等价）、文档数字一致性、网络 STDP 诊断数组一致性、发布验收脚本 2 测试、稳态突触缩放 5 测试、在线稳态缩放 15 测试、电导在线稳态缩放 16 测试、三脉冲 STDP 24 测试、电导三脉冲 STDP 24 测试） |
| 一键验收 | `verify.ps1` → `SPIKING_LAB_VERIFY: PASS`（自动探测可用 Python，本机 2027-01-01 Round 23 实跑 178 passed in 16.90s；`-Python` 可显式指定） |
| LIF | 200 ms，I=1.5 nA，20–180 ms → 5 spikes；vs Brian2 Δv 1.35e-13 mV，7/7 匹配 |
| Izhikevich | 400 ms，I=10，20–180 ms → 9 spikes；vs Brian2 Δv 4.92e-12、Δu 1.07e-14，10/10 匹配 |
| AdEx | 500 ms，I=700 pA → 5 spikes；vs Brian2 Δv 2.77e-10、Δw 1.02e-12，5/5 匹配 |
| HH | 100 ms，I=10 µA/cm²，20–100 ms → 6 spikes，vmax 40.2 mV；vs Brian2 Δv 8.52e-13，7/7 匹配 |
| STDP | pre=[10,40] ms, post=[20,50] ms, w0=0.5 → w≈0.509621；单对 +10/−10 ms 与 Brian2 完全一致 |
| 网络（LIF 80E+20I） | 300 ms, seed=0 → 613/613 发放逐神经元时间戳一致，最大差 5.68e-14 ms，逐神经元计数一致（vs Brian2 2.11.0；`tau_syn_eff` 对齐 Euler 衰减） |
| 网络统计指标 | 同一网络 10 ms 分箱：平均发放率 20.4333 Hz、30 箱群体率直方图、逐神经元 Fano 均值 0.7957、ISI CV 均值 0.0532（99 个 ≥3 发放神经元）；ours vs Brian2 最大绝对差：平均率/直方图/Fano 为 0，ISI CV 6.38e-16（阈值 1e-9） |
| 稀疏网络（CSR） | `simulate_lif_network_sparse`：同一权重矩阵下与稠密动力学逐发放一致（时间戳/计数相同、v_final 差 0）。100 ms 基准：sparse N=10,000（8000E+2000I, p=0.02）nnz=1,999,379、权重存储 24,032,552 B、14,260 发放、3.361 s（dense N=1000 为 8,000,000 B、1803 发放、0.155 s；耗时机依赖） |
| 电导网络（AMPA/GABA_A 型指数电导） | `simulate_lif_network_conductance(_sparse)`：80E+20I，300 ms，seed=0 → 753 发放，与 Brian2 2.11.0 753/753 逐神经元时间戳一致（最大差 5.68e-14 ms，计数一致）；同权重稠密/稀疏一致。方向检验（40E+10I，200 ms）：基准 187、无抑制 343、无兴奋 135 发放 |
| 在线网络级 STDP | `spiking_lab.plasticity.simulate_lif_network_stdp`：稠密 80E+20I，300 ms，seed=0，a+=0.01 / a-=0.0105 / tau±=20 ms / w∈[0,1] nA → 830 个已有兴奋性突触改变（441 增强 / 389 减弱，max|Δw|=0.06290 nA，sum Δw=1.1039 nA）；抑制权重不变、无新连接、限幅有效；基线 613 发放 / 20.43 Hz → STDP 620 发放 / 20.67 Hz；零学习幅值时与 `simulate_lif_network` 逐发放/逐权重完全一致 |
| 稀疏在线网络级 STDP | `spiking_lab.plasticity.simulate_lif_network_stdp_sparse`：CSR 800E+200I，p=0.1，100 ms，seed=0，同 STDP 参数 → 99,439 个存储突触；69,112 个已有兴奋性突触改变（35,048 增强 / 34,064 减弱，max|Δw|=0.01987 nA，sum Δw=1.3643 nA）；抑制权重不变、无新连接、限幅有效；基线 1,664 发放 / 16.64 Hz → STDP 1,662 发放 / 16.62 Hz；零学习幅值时与 `simulate_lif_network_sparse` 逐发放/逐权重完全一致；`weights`/`initial_weights`/`weight_delta` 均为 CSR |
| 电导型在线网络级 STDP | `spiking_lab.plasticity.simulate_lif_network_conductance_stdp`：稠密电导 80E+20I，300 ms，seed=0，a+=0.001 / a-=0.00105 µS / tau±=20 ms / w∈[0,0.1] µS → 存储 1,033 个突触（830 个可塑兴奋性突触）；820 个已有兴奋性突触改变（485 增强 / 335 减弱，max|Δw|=0.007635 µS，sum Δw=0.31893 µS）；抑制权重不变、无新连接、限幅有效；基线 753 发放 / 25.10 Hz → STDP 777 发放 / 25.90 Hz；零学习幅值时与 `simulate_lif_network_conductance` 逐发放/逐权重/`v_final` 完全一致 |
| 稀疏电导型在线网络级 STDP | `spiking_lab.plasticity.simulate_lif_network_conductance_stdp_sparse`：稀疏 CSR 电导 80E+20I，300 ms，seed=0，a+=0.001 / a-=0.00105 µS / tau±=20 ms / w∈[0,0.1] µS → 存储 1,052 个突触（813 个可塑兴奋性突触）；751 个已有兴奋性突触改变（464 增强 / 287 减弱，max|Δw|=0.007823 µS，sum Δw=0.21747 µS）；抑制权重不变、无新连接、限幅有效；基线 558 发放 / 18.60 Hz → STDP 559 发放 / 18.63 Hz；零学习幅值时与 `simulate_lif_network_conductance_sparse` 逐发放/逐权重/`v_final` 完全一致；`weights`/`initial_weights`/`weight_delta` 均为 CSR |
| 网络 STDP 诊断图 | `python benchmarks\plot_results.py` → 四张 2×2 图：电导稠密 `network_conductance_stdp_diagnostics.png`（753→777 发放，830 个可塑兴奋性突触中 820 个改变）、电导稀疏 `network_conductance_stdp_sparse_diagnostics.png`（558→559 发放，813 个中 751 个改变）、电流稠密 `network_stdp_diagnostics.png`（613→620 发放，830 个中 830 个改变）、电流稀疏 `network_stdp_sparse_diagnostics.png`（1,664→1,662 发放，79,649 个中 69,112 个改变）；每个网络 2×2：baseline/STDP 发放栅格、10 ms 群体发放率、初始 vs STDP 后权重直方图（电导 µS/电流 nA 自动标注）；`tests/test_network_stdp_diagnostics.py` 2 个测试校验 JSON `diagnostics` 数组与汇总一致 |
| 电导 STDP 共享核心 | `spiking_lab.plasticity._simulate_conductance_stdp_dynamics`：稠密电导与稀疏 CSR 电导两条网络 STDP 共用同一动力学核心；同一权重矩阵 dense `ndarray` vs CSR、零学习幅值与默认参数下逐发放/逐权重/逐计数一致，CSR 结果保持 CSR；新增 `test_conductance_stdp_core_dense_and_csr_match_on_same_weights`（电导 STDP 测试文件 6 tests） |
| 电流 STDP 共享核心 | `spiking_lab.plasticity._simulate_stdp_dynamics`：稠密电流与稀疏 CSR 电流两条网络 STDP 共用同一动力学核心；同一权重矩阵 dense `ndarray` vs CSR、零学习幅值与默认参数下逐发放/逐权重/逐计数/`weight_updates` 一致，CSR 结果保持 CSR；新增 `test_stdp_core_dense_and_csr_match_on_same_weights`（稠密 STDP 测试文件 7 tests） |
| 电流型 STDP 诊断图（Round 17） | 稠密/稀疏电流 benchmark JSON 内嵌 `connectivity.plastic_excitatory_synapses` 与 `diagnostics`（发放时间/神经元索引、初始/最终已连接可塑兴奋性权重 nA、`bin_ms=10.0`）；`benchmarks/plot_results.py` 按数组键自动标注 µS/nA，生成 `docs/images/network_stdp_diagnostics.png` 与 `network_stdp_sparse_diagnostics.png`；新增 `test_current_network_stdp_diagnostics_match_summaries`（诊断测试文件 2 tests，总测试 92 passed） |
| 发布验收脚本（Round 18） | `py -3 verify_release.py` 一键完成 build wheel+sdist、解压 sdist 跑 pytest、fresh `--system-site-packages` venv 装 wheel 并做零学习稀疏 STDP smoke（校验模块来自 venv site-packages）；`--outdir` 可指定新目录，PASS 标记 `SPIKING_LAB_RELEASE_VERIFY: PASS`；`tests/test_release_script.py` 2 个测试（CLI help、唯一 wheel/sdist 检测），总测试 94 passed；Round 18 实跑：wheel 16,186 B / sdist 538,004 B，sdist pytest 94 passed（13.33 s），wheel smoke 0.1.0、9 keys、CSR (30,30)、`weight_updates` 0.0、spikes 30 |
| 稳态突触缩放（Round 19） | `spiking_lab.homeostasis.homeostatic_synaptic_scaling`：对已有正权 E→E 权重乘性缩放到目标均值，零权/抑制块不变，dense 与 CSR 返回同类型且 CSR 保留结构；参考 Turrigiano 2008。`benchmarks/homeostasis_demo.py`（稠密电流 80E+20I，300 ms，seed=0，613→620 发放）：663 个 E→E 连接均值 0.10000 → 0.10110 nA（+1.10%），scale=0.98910 后回到 0.10000 nA，0 裁剪、全部 checks true；`tests/test_homeostasis.py` 5 个测试（dense/CSR/裁剪/校验/STDP 后恢复），总测试 114 passed |
| 在线稳态突触缩放（Round 20） | `simulate_lif_network_stdp(_sparse)` 新增成对可选参数 `homeostasis_interval` / `homeostasis_target_mean`：每 interval 末（该步 STDP 更新之后）对已有正权 E→E 块乘性缩放回 target，E→I/抑制/零权不动、CSR 结构保持；返回 dict 新增 `homeostasis_events`（10 keys），禁用时逐位一致，`weight_updates` 只计 STDP。`benchmarks/homeostasis_online_demo.py`（80E+20I，3000 ms，seed=0，a+=0.02/a-=0.01，interval=100 ms，target=0.1 nA）：无控制 E→E 正权均值 0.10000→0.93809 nA（+838.09%，52.64% 顶到 w_max=1.0，16336 发放/54.45 Hz）；受控 30 事件后均值 0.10000 nA（drift 0.0%）、max 0.4668、0 条顶到 w_max、6349 发放/21.16 Hz，全部 checks=true；`tests/test_homeostasis_online.py` 15 tests |
| 电导型在线稳态突触缩放（Round 21） | 电导型稠密/稀疏 `simulate_lif_network_conductance_stdp(_sparse)` 新增成对可选参数 `homeostasis_interval` / `homeostasis_target_mean`：每 interval 末（该步 STDP 更新之后）对已有正权 E→E 峰电导（µS）乘性缩放回 target，E→I/抑制/零权不动、CSR 结构保持；返回 10 keys（含 `homeostasis_events`），禁用时逐位一致，`weight_updates` 只计 STDP。`benchmarks/homeostasis_online_conductance_demo.py`（80E+20I 稠密电导，3000 ms，seed=0，a+=0.005/a-=0.0025 µS，interval=100 ms，target=0.01 µS）：无控制 E→E 正权均值 0.01000→0.05746 µS（+474.65%，31.07% 顶到 w_max=0.1 µS，90174 发放/300.58 Hz）；受控 30 事件后正权均值 0.01000 µS（drift 0.0%）、max 0.02835、0 条顶到 w_max、1 条被压到 0（662 条正权连接）、69325 发放/231.08 Hz，全部 6 个 checks=true；`tests/test_homeostasis_online_conductance.py` 16 tests |
| 三脉冲 STDP（Round 22） | 电流型稠密/稀疏 `simulate_lif_network_stdp(_sparse)` 新增成对可选参数 `a3_plus` / `a3_minus`（默认 None，有限非负）/ `tau_plus_triplet`=101 ms / `tau_minus_triplet`=110 ms：后脉冲 `+r1·(A2+ + A3+·o2)`、前脉冲 `−o1·(A2− + A3−·r2)`（all-to-all 慢速痕迹三脉冲项；Pfister & Gerstner 2006；默认参数取 NEST `stdp_triplet_synapse`）；禁用时与配对版逐位一致。`benchmarks/triplet_stdp_demo.py`（80E+20I 电流型，300 ms，seed=0，a+=0.01/a-=0.0105，a3+=0.0062/a3-=0.00023，i_bg 1.1–1.6 五档）：triplet/pair 的 E→E 平均 |Δw| 比值 1.38→1.67→2.05→2.78→4.94 单调上升，triplet 平均 E→E Δw 全为正（0.00926→0.12278 nA），权重有界有限、结构零权与抑制保持、稀疏 CSR 结果一并记录，8 个 checks 全 true；`tests/test_triplet_stdp.py` 24 tests。限制：仅电流型稠密/稀疏、all-to-all（非最近邻）；电导型仍仅配对 |
| 电导三脉冲 STDP（Round 23） | 电导型稠密/稀疏 `simulate_lif_network_conductance_stdp(_sparse)` 新增成对可选参数 `a3_plus` / `a3_minus`（默认 None，有限非负）/ `tau_plus_triplet`=101 ms / `tau_minus_triplet`=110 ms：更新式同电流型（后脉冲 `+r1·(A2+ + A3+·o2)`、前脉冲 `−o1·(A2− + A3−·r2)`，all-to-all 慢痕迹），权重单位 µS（默认 a+=0.001/a-=0.00105、w∈[0,0.1] µS）；禁用时与配对版逐位一致。`benchmarks/triplet_stdp_conductance_demo.py`（80E+20I 稠密电导，300 ms，seed=0，a+=0.001/a-=0.00105，a3+=6.2e-05/a3-=2.3e-06，i_bg 1.1–1.6 五档）：triplet/pair 的 E→E 平均 |Δw| 比值 1.30→1.35→1.68→2.54→5.25 单调上升，triplet 平均 E→E Δw 全为正（0.00077→0.00756 µS）、triplet 最大权重 0.07486 µS、0 条顶到 w_max=0.1 µS、结构零权与抑制保持、稀疏 CSR 结果一并记录，8 个 checks 全 true；`tests/test_triplet_stdp_conductance.py` 24 tests。限制：all-to-all（非最近邻）；无奖赏调制/结构可塑性 |
| 数值稳定性 | HH dt 收敛阶 3.68/3.86/3.94（期望 4）；dt=0.1 发散（误差曲线边界） |
| SNN 玩具任务 | 60 次线索 A + 教师配对 → w=[0.9673, 0.5]；A 发放 [10.0] ms，B 不发放 |
| 发布 | 当前树重建（2027-01-01，Round 23，`--outdir tmp/r23-release-verify-1`）：`py -3 verify_release.py` → wheel 19,990 B / sdist 570,722 B；sdist 解压后 pytest **178 passed（17.42 s）**；干净 `--system-site-packages` venv 安装 wheel 后 0.1.0、10 keys（含 `homeostasis_events` 空列表）、CSR (30,30)、weight_updates 0.0、spikes 30、conductance_events 2、conductance_mean_after_uS 0.02，`SPIKING_LAB_RELEASE_VERIFY: PASS`；`MANIFEST.in` 包含 `verify_release.py`，脚本含 `--outdir` 与失败即退出 |

## 交付物

- 代码：`src/spiking_lab/{models,stdp,tasks,network,plasticity,homeostasis,analysis}.py`
- notebooks：`notebooks/01-lif.ipynb` … `07-balanced-network.ipynb`
- 基准：`benchmarks/{fi_curve,toy_stdp_learning,toy_task,compare_brian2_lif,compare_brian2_network,compare_brian2_network_stats,compare_brian2_conductance,network_sparse_scaling,network_stdp_demo,network_stdp_sparse_demo,network_conductance_stdp_demo,network_conductance_stdp_sparse_demo,homeostasis_demo,homeostasis_online_demo,homeostasis_online_conductance_demo,triplet_stdp_demo,triplet_stdp_conductance_demo,dt_convergence,lif_analytic,plot_results}.py` + `benchmarks/results/*.json` + `docs/images/*.png`
- 文档：`README.md`、`CHANGELOG.md`、`CITATION.cff`、`docs/article-01-spiking-models.md`、`docs/article-02-brian2-fix-campaign.md`、`docs/model-card.md`、`docs/talk-hh-izhikevich-10min.md`、`docs/release-v0.1.md`
- 本地 git：`main`，tag `v0.1.0`；GitHub 仓库 `https://github.com/shichen521/spiking-lab`（2026-12-26 已推送，CI 通过）

## 复现

在仓库根目录（本地为 `projects/spiking-lab`，远端 clone 后为 `spiking-lab`）执行：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File verify.ps1
py -3 verify_release.py
python -X utf8 benchmarks\fi_curve.py
python -X utf8 benchmarks\toy_stdp_learning.py
python -X utf8 benchmarks\toy_task.py
python -X utf8 benchmarks\compare_brian2_lif.py
python -X utf8 benchmarks\dt_convergence.py
```

## 下一步

1. GitHub 已推送（`main 8971dc2`、tag `v0.1.0`、CI 通过），D 证据台账外链已补齐；后续发布 release 并收集外部反馈；
2. 挑 snntorch / Brian2 / SpikingJelly / Lava 的 good-first-issue 提第 1 个神经 OSS PR；
3. 录 10 分钟 HH/Izhikevich 讲清视频，发文章拿外部反馈（目标 ≥1 条）。
