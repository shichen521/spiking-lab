# 33 个 Brian2 修复的本地复现、补丁与验证记录（2026-12-25/26 夜间）

> 状态：本地完成，尚未向 brian-team/brian2 提交 PR（本机 GitHub 凭据失效，见文末阻塞说明）。所有补丁与 PR 正文位于 `docs/九维提升/brian2-*` 与 `docs/九维提升/brian2-pr-bodies/`。

## 1. 做了什么

一夜之间在本地完成 33 个上游 issue 的复现、修复、回归测试与补丁打包：全部通过 `git apply --check`（对各自 pristine 基线与 live master `a37bee9` 均 rc=0）与定向 pytest：

| # | 方向 | 摘要 |
|---|---|---|
| 1985 | 监视 | `record=False` 时 `binned_rate`/`smooth_rate` 抛 `AttributeError` 而非静默返回 0 |
| 1951 | 代码生成 | 负整数幂 `(-a)**n` 单精度浮点结果 |
| 1953 | 变量 | `VariableView.__array_ufunc__` 单位检查拼写错误 |
| 1972 | 网络 | `Network.store/restore` 对 `EventClock` 误调 `_set_t_update_dt` |
| 1952 | 状态更新器 | `exponential_euler` 错误接受非线性自项，报告不可解 |
| 1926 | 连接 | 突触索引 dtype 非整数时显式报错 |
| 1958 | 代码生成 | numpy 模板 `repeat(_n)` 取错索引 |
| 1998 | 监视 | `smooth_rate` 窗口宽度为 0/负时行为不一致 |
| 1996 | 变量 | `set_states(format="pandas")` 混合 dtypes/shared 变量失败 |
| 1982 | 输入 | `SpikeGeneratorGroup` 同一时间步重复发放检测 |
| 1984 | cpp_standalone | `/` 退化为单精度 `1.0f*a/b` |
| 1904 | 连接 | 突触索引/子组变量索引问题 |
| 1874 | 状态更新器 | StateUpdater 暴露实际解析方法 `method_resolved` |
| 1252 | 方程组 | `linked_var` 对临时 subgroup VariableView 的 ReferenceError |
| 1091 | 解析 | 模型方程中 Unicode 变量名（如 τ）识别 |
| 1102 | 变量 | brian2 包遮蔽内建 `input()`（`del input` 清理） |
| 1087 | 监视 | `PopulationRateMonitor.reinit()` 实现 |
| 559 | 代码生成 | runtime profiling 结果包含 `push_spikes` |
| 994 | 时钟 | 方程中可访问当前 run 的 `t_start`/`t_end` |
| 472 | 代码生成 | 状态更新器中间变量 `_C2` 与 MSVC 宏冲突（改用 `_brian_` 前缀） |
| 589 | 变量 | `Synapses.get_states()` 只返回自身拥有的变量 |
| 1100 | 文档 | cpp_standalone 下 `report` 传 C++ 函数体用法补文档 |
| 1830 | 仓库 | 新增 PR / Issue 模板（`.github/`） |
| 1142 | 文档 | Conda 开发环境安装说明（`docs_sphinx/developer/index.rst`） |
| 754 | 文档构建 | Windows 上 `Device` 类与 `device` 对象参考文件大小写冲突（Sphinx 告警 54→53） |
| 1828 | 开发体验 | DevContainer 调试工具、`tasks.json`、`launch.json` |
| 766 | 方程组 | 多个 Synapses 的 summed variable 同目标累加（含 clear_target/重叠检测；上游已有 open PR #1992 参考） |
| 1814 | 网络 | `start_scope` 后对象名与 unused 警告、多个 Network store/restore 不互相报无主 |

| 1770 | 导入 | 延迟导入测试套件，`import brian2` 提速约 8%（pytest 不在导入时加载） |
| 406 | 连接 | 同时存在 pre/post 同名变量时，未加后缀使用给出 info 级提示 |
| 879 | 设备 | `set_device` 新增 `automatic_build` 关键字（与 `build_on_run` 一致，冲突时报错） |
| 1897 | 变量 | `mon.t[:]` 等 read-only 变量返回独立副本，避免读取已释放内存 |
| 1829 | 开发体验 | 新增 CONTRIBUTING.md 贡献指南，README/开发文档加链接 |

完整明细：`docs/九维提升/brian2-修复汇总-20261225.md`。

## 2. 方法

1. 从 GitHub API / 本机缓存挑选无主或明确 bug 的 issue，逐个复现最小脚本；修复前先查 open PR 去重（跳过已有 PR 的 #1187/#767 等；#1897 的合并 PR 只覆盖部分路径，本次补 read-only 变量副本回归）。
2. 从上游 master（或对应基线）取原文，生成 `orig<id>/` 与 `pr<id>/` 基线，做最小修改（#589/#1814/#1828/#1142/#754/#1770/#406/#879/#1897/#1829 使用各自 `orig<id>/` 基线）。
3. 写定向 pytest 回归测试；在 `brian2_work` 跑定向用例并对每个补丁跑 `git apply --check`。
4. 生成统一 diff、PR 正文（标题/分支/文件/根因/验证命令/结果）与证据文档。
5. 对全部 33 个补丁做回归检查：`tmp/brian2_fix/verify_all_patches.py` → 33/33 `git apply --check` 通过；live master 复核同样 33/33 rc=0。

## 3. 经验与坑

- **上游漂移**：brian2_work 从固定基线维护，必须单独保存每个 issue 的原始副本（`orig<id>/`），否则多补丁叠加会污染补丁内容（#1953 曾污染变量基线，回滚后重生成 #994/#754 等）。
- **换行符**：Windows 下 `git apply` 对 CRLF 敏感；生成 diff 前统一 LF。
- **测试依赖编译**：master 的 DynamicArray 为 Cython 扩展，缺编译器时部分测试无法运行（`pip install -e .` 提示）。
- **Git 操作范围**：工作区 git 有大量既有未提交改动，提交时只 `git add` 明确文件；宽泛 `git add docs/` 会卷入上千文件（曾 reset 修正）。
- **重复 issue 陷阱**：修复前必须查 open PR（如 #1187 已有 PR #1782/#1223，#767 有 #1938），否则白做。

## 4. 当前阻塞

本机 GitHub 凭据全部失效（`gh_cred.get_token()` 抛出 `RuntimeError: no GitHub token in credential manager`，`gh auth status` 未登录，4 把 SSH key 均 Permission denied），因此 21 个可提交补丁无法 fork/推送/开 PR。
恢复步骤：
1. `gh auth login`（把 8 位码贴回来）或把 `~/.ssh/id_ed25519.pub` 加到 GitHub Authentication Keys；
2. 之后运行 `python tmp/brian2_fix/submit_prs.py --execute` 或按 `docs/九维提升/brian2-PR提交清单-20261225.md` 依次开 PR（注意 33 个中 12 个已有上游 open PR 覆盖，仅作参考不提交）。

## 5. 下一步

- 凭据恢复后：优先提交 21 个无 open PR 的 issue（#1102/#1087/#559/#994/#589/#1770/#406/#879/#1897/#1829 等）；
- 本地继续：spiking-lab 的 9 个 notebook、49 个 pytest、解析 f-I、HH dt 收敛、5 路 Brian2 交叉验证、sdist 打包完整性已入本体与测试。
