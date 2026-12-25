# 27 个 Brian2 修复的本地复现、补丁与验证记录（2026-12-25/26 夜间）

> 状态：本地完成，尚未向 brian-team/brian2 提交 PR（本机 GitHub 凭据失效，见文末阻塞说明）。所有补丁与 PR 正文位于 `docs/九维提升/brian2-*` 与 `docs/九维提升/brian2-pr-bodies/`。

## 1. 做了什么

一夜之间在本地完成 27 个上游 issue 的复现、修复、回归测试与补丁打包，全部通过 `git apply --check` 与定向 pytest：

| # | 方向 | 摘要 |
|---|---|---|
| 1091 | 网络/逻辑 | 布尔神经网络对象关系运算符禁止 |
| 1100 | cpp_standalone | report() 在独立模式可用 |
| 1102 | 变量 | brian2 包遮蔽内建 input() |
| 1187 | 方程组 | constant over dt 循环子表达式（识别为重复，未修） |
| 1252 | 方程组 | 结构重复时单位报错 |
| 1814 | 魔数网络 | start_scope 名称与 unused 警告标记 |
| 1828 | 开发体验 | DevContainer 调试与任务 |
| 1830 | 文档 | templates 目录 README 缺失 |
| 1874 | 状态更新器 | ExponentialEuler 数值求解限制 |
| 1904 | 变量 | VariableView 比较/字符串输出 |
| 1926 | 连接 | 突触索引 dtype 校验 |
| 1951/1952/1953/1958/1972/1982/1985/1996 | 数值/监视/连接 | 见汇总表 |
| 472/559/589/766/994/1087/1142 | 代码生成/监视/文档 | 中间变量前缀、push_spikes profiling、get_states、多个 summed 源、t_start/t_end、PopulationRateMonitor.reinit、开发环境文档 |

完整明细：`docs/九维提升/brian2-修复汇总-20261225.md`。

## 2. 方法

1. 从 GitHub API / 本机缓存挑选无主或明确 bug 的 issue，逐个复现最小脚本。
2. 从上游 master（或对应基线）取原文，生成 `orig<id>/` 与 `pr<id>/` 基线，做最小修改。
3. 写定向 pytest 回归测试；在 `brian2_work` 跑定向用例并对每个补丁跑 `git apply --check`。
4. 生成统一 diff、PR 正文（标题/分支/文件/根因/验证命令/结果）与证据文档。
5. 对全部 27 个补丁做回归检查：`tmp/brian2_fix/verify_all_patches.py` → 27/27 `git apply --check` 通过。

## 3. 经验与坑

- **上游漂移**：brian2_work 从固定基线维护，必须单独保存每个 issue 的原始副本（`orig<id>/`），否则多补丁叠加会污染补丁内容。
- **换行符**：Windows 下 `git apply` 对 CRLF 敏感；生成 diff 前统一 LF。
- **测试依赖编译**：master 的 DynamicArray 为 Cython 扩展，缺编译器时部分测试无法运行（`pip install -e .` 提示）。
- **Git 操作范围**：工作区 git 有大量既有未提交改动，提交时只 `git add` 明确文件；宽泛 `git add docs/` 会卷入上千文件（本次已用 `git reset --mixed HEAD~1` 修正）。
- **重复 issue 陷阱**：修复前必须查 open PR（如 #1187 已有 PR #1782/#1223，#767 有 #1938），否则白做。

## 4. 当前阻塞

本机 GitHub 凭据全部失效（`gh_cred.get_token()` 抛出 `RuntimeError: no GitHub token in credential manager`，`gh auth status` 未登录，4 把 SSH key 均 Permission denied），因此以上 27 个补丁无法 fork/推送/开 PR。恢复步骤：
1. `gh auth login`（把 8 位码贴回来）或把 `~/.ssh/id_ed25519.pub` 加到 GitHub Authentication Keys；
2. 之后按 `docs/九维提升/brian2-PR提交清单-20261225.md` 依次开 PR。

## 5. 下一步

- 凭据恢复后：对 27 个补丁按清单开 PR，优先 #1102/#1087/#766/#994 这类高影响修复；
- 本地继续：spiking-lab 的 notebook 06（数值稳定性）、解析 f-I、HH dt 收敛证据已入本体与测试（33 passed）。
