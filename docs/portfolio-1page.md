# spiking-lab — 1 页作品集（v0.1.0）

**一句话**：一个可复现、可教学、带测试的脉冲神经网络建模套件：LIF / Izhikevich / Hodgkin–Huxley + STDP，5 个中文 notebook，26 个 pytest 测试（含 notebook 代码单元执行与基准 golden 断言），固定随机种子；LIF / Izhikevich / HH 轨迹均与 Brian2 2.11.0 吻合（最大差 1.35e-13 / 4.92e-12 / 8.52e-13）。

## 解决什么问题

学计算神经/SNN 时最常见的坑是「模型跑出来了但不可复现、参数和代码散落」。spiking-lab 把三个经典单神经元模型与 STDP 放进一个固定结构：同一套 `simulate_*` 接口、固定种子、JSON 结果、pytest + `verify.ps1` 一键验收；中文 notebook 从公式讲到结果。

## 可验证数字（本机实跑）

| 项 | 结果 |
|---|---|
| 测试 | `python -m pytest tests -q` → 34 passed（含 6 个 notebook 代码单元执行、解析 f-I 与 HH dt 收敛断言；有 brian2 时 +4 跨校验（LIF/Izhikevich/HH/STDP）） |
| 一键验收 | `verify.ps1` → `SPIKING_LAB_VERIFY: PASS` |
| LIF | 200 ms，I=1.5 nA，20–180 ms → 5 spikes |
| Izhikevich | 400 ms，I=10，20–380 ms → 9 spikes |
| HH | 100 ms，I=10 µA/cm²，10–90 ms → 6 spikes，vmax 40.2 mV |
| STDP | pre=[10,40] ms, post=[20,50] ms, w0=0.5 → w≈0.509621 |
| SNN 玩具任务 | 60 次线索 A + 教师配对 → w=[0.9673, 0.5]；A 发放 [10.0] ms，B 不发放 |
| 发布 | `python -m build` → wheel 6,275 B / sdist 9,455 B；干净 venv 安装 wheel 后 import OK（0.1.0） |

## 交付物

- 代码：`projects/spiking-lab/src/spiking_lab/{models,stdp,tasks}.py`
- notebooks：`notebooks/01-lif.ipynb` … `05-toy-task.ipynb`
- 基准：`benchmarks/{fi_curve,toy_stdp_learning,toy_task,plot_results}.py` + `benchmarks/results/*.json` + `docs/images/*.png`
- 文档：`README.md`、`CHANGELOG.md`、`CITATION.cff`、`docs/article-01-spiking-models.md`、`docs/talk-hh-izhikevich-10min.md`、`docs/release-v0.1.md`
- 本地 git：`main`，tag `v0.1.0`，commit `0ba2384`；仓库已建 `https://github.com/shichen521/spiking-lab`（推送待 GitHub 凭据/网络恢复）

## 复现

```powershell
cd C:\Users\25329\Documents\deepseek-harness\default-workspace\projects\spiking-lab
powershell -NoProfile -ExecutionPolicy Bypass -File verify.ps1
python -X utf8 benchmarks\fi_curve.py
python -X utf8 benchmarks\toy_stdp_learning.py
python -X utf8 benchmarks\toy_task.py
```

## 下一步

1. 凭据/网络恢复后 `git push -u origin main --tags`，发布 GitHub release，把链接填进 `docs/九维提升/D-证据台账.json`；
2. 选 snntorch / Brian2 / SpikingJelly / Lava 的 good-first-issue 提第 1 个神经 OSS PR；
3. 录 10 分钟 HH/Izhikevich 讲清视频，发文章获外部反馈（目标 ≥3 条）。
