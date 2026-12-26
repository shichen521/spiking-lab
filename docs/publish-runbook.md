# 发布与外部证据执行手册（凭据恢复后 30 分钟内完成）

> 背景：本机 GitHub token / SSH 全部失效，所有对外步骤停滞。恢复后按本清单顺序执行。

## A. spiking-lab 首次公开（10 分钟）
1. 登录：`gh auth login`（8 位码），并确认 `git remote -v` 指向 `shichen521/spiking-lab`。
2. `cd projects/spiking-lab && git push -u origin main`；`git push --tags`（v0.1.0 本地 tag）。
3. 在 GitHub 创建 Release `v0.1.0`，附件上传 `dist/spiking_lab-0.1.0-py3-none-any.whl` 与 `dist/spiking_lab-0.1.0.tar.gz`，正文用 `docs/release-v0.1.md`。
4. 验证公开可读：`git ls-remote https://github.com/shichen521/spiking-lab.git`；把仓库 URL 填入：
   - `docs/九维提升/D-证据台账.json`（3 行 rows[].link + evidence/d-association-h1.json 的 link）
   - `docs/九维提升/spiking-lab-进度-20261225.md`
5. 把 GitHub Actions CI 跑绿（`.github/workflows/ci.yml`）截图/记录 URL 作为外部证据。
6. `git commit` 更新台账并汇报。

## B. Brian2 33 个补丁开 PR（21 个无 open PR 可提交）
1. 可提交的 21 个（无上游 open PR）：#1998/#1984/#1904/#1874/#1252/#1091/#1102/#1087/#559/#994/#472/#589/#1100/#1830/#1142/#754/#1770/#406/#879/#1897/#1829（按正文与汇总表核对；另 12 个已有上游 open PR 覆盖，不要提交）。优先级：1102 → 1087 → 559 → 994 → 589 → 1770 → 406 → 879 → 1897 → 1829。
2. 每个：`gh repo fork brian-team/brian2 --clone=false`；从 `brian2_master` 新建分支 `fix/<id>-<slug>`；`git apply tmp/brian2_fix/0001-issue-<id>-*.patch`；跑定向测试；push；`gh pr create --title ... --body-file docs/九维提升/brian2-pr-bodies/<id>.md`。
3. 33 个补丁的 `git apply --check` 已在本机全部通过（见 `tmp/brian2_fix/verify_all_patches.py` 输出，33/33 rc=0）；注意 #589/#1814/#1828/#1142/#754/#1770/#406/#879/#1897/#1829 有独立基线目录。
4. 每个 PR 记录 URL 回填 `docs/九维提升/brian2-PR提交清单-20261225.md` 与 L6 在途 PR 表；`submit_prs.py` 已内置 manifest 与 dry-run 校验。

## C. 恢复后的核验
- `gh auth status`；`git config --list --show-origin | findstr signing`；`gh_cred` 不再报 no token；
- 跑 `powershell -NoProfile -ExecutionPolicy Bypass -File ops\offpeak.ps1` 确认非峰段再做推送/CI。
