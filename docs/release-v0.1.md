# spiking-lab v0.1 发布说明（本地草稿）

日期：2026-12-25

## 内容

- **模型**：LIF、Izhikevich、Hodgkin–Huxley（RK4）；全部函数无外部状态，随机种子可复现。
- **学习**：经典 pair-based STDP 与按突触组织的 `simulate_stdp_synapses`。
- **Notebook**：01 LIF、02 Izhikevich、03 HH、04 STDP、05 SNN 线索关联学习玩具任务、06 数值稳定性（解析 f-I 与 HH dt 收敛）。
- **基准**：f-I 曲线（三模型）、STDP 50-trial 关联学习、SNN 60-trial 线索学习、Brian2 交叉验证（LIF/Izhikevich/HH/AdEx/STDP）、HH dt 收敛；sdist 已包含 notebooks/、benchmarks/、tests/。
- **验收**：`python -m pytest tests -q` → 49 passed（含 5 个跨模拟器校验、9 个 notebook 执行、解析 f-I 与 HH dt 收敛断言）；`powershell -File verify.ps1` → `SPIKING_LAB_VERIFY: PASS`。
- **文档**：`docs/article-01-spiking-models.md`、`docs/talk-hh-izhikevich-10min.md`。

## 复现命令

```powershell
cd spiking-lab  # 本地路径：projects\spiking-lab
python -m pytest tests -q
powershell -NoProfile -ExecutionPolicy Bypass -File verify.ps1
python -X utf8 benchmarks\fi_curve.py
python -X utf8 benchmarks\toy_stdp_learning.py
python -X utf8 benchmarks\toy_task.py
```

## 已知限制

- 尚未发布到 GitHub（本地 git 已提交并 tag；推送需要 GitHub 凭据/网络，当前受阻）。
- 无真实数据/神经形态数据集基准；W5–8 计划中的 MNIST/DVS 级基准未做。
- 无 online/三因子可塑性、无 GPU 后端。

## 待对外动作（需授权/网络）

1. 重建 GitHub 凭据并 `git push` `main` + tag `v0.1.0`；
2. 在 GitHub 创建 release，附 `dist/` 的 wheel 与 sdist；
3. 把 commit/release 链接填回 `docs/九维提升/D-证据台账.json`；
4. W3–4 提交第 1 个神经 OSS PR。
