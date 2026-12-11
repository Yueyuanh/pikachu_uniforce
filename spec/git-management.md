# Git 分支、实验版本与 pre_train 晋级规范

状态：`v0.5-draft`

本规范仅适用于 `mjlab` 仓库。它约束源码分支、训练所引用的 commit、远端备份和稳定模型晋级；
实验产物目录仍以 [experiment-logging.md](experiment-logging.md) 为准。

## 核心原则

1. `main` 是可训练、可回放的唯一集成主线，不是混合实验草稿区。
2. 分支名只表示工作意图；Task ID、实验 ID、run ID 和 commit SHA 才是实验身份。
3. 一个分支只承载一个任务族或一个明确假设。不同机器人代际、Task ID 或实验假设不得长期混在
   同一未合并分支。
4. `3-pilot`、`4-full` 和 `pre_train` 候选必须绑定已推送、可从远端取回的 commit。
   `1-sanity`/`2-smoke` 是可选临时检查，不阻塞晋级；使用时应记录，测完可删除其产物。
5. 被 run、报告或模型引用的 commit 不得被 amend、rebase 或 force-push 到不可达。
6. `logs/` 是训练证据，`pre_train/` 是经过选择的稳定部署 corpus；二者不能因为“文件较新”自动互转。
7. `spec/` 本身必须纳入版本控制；规范只存在于本地未追踪文件时，不构成可执行的仓库约定。

## 一页速查：什么时候建分支、commit、push、晋级

| 触发场景 | 必须动作 | 明确禁止 |
| --- | --- | --- |
| 新增/修改 Task ID、机器人资产、奖励、观测、动作、终止、课程、训练配置 | 先建 `task/` 或 `exp/` 分支，再改代码 | 直接在 `main` 上开发训练变更 |
| 提出一个可证伪的训练假设或改有效配置 | 新建 `exp/<robot>-<task>-eNN-<hypothesis>-<YYYYMMDD>`，`eNN` 与实验目录一致 | 在别人的 `exp/` 分支上叠加；只改 `R` 却新建分支 |
| 共享框架、工具、脚本改动 | `feat/`；已知缺陷用 `fix/` | 与某个实验的奖励/配置混在同一 commit |
| 可选 `1-sanity` | 可以 dirty；在 run 内保存 `git.patch` 和 `git status`；产物可临时保留 | 把 dirty run 当作基线或晋级候选 |
| 可选 `2-smoke` | 提交本次实际使用的任务代码与默认配置；产物可临时保留 | 只在工作树里训练，事后无法复现 |
| 启动 `3-pilot` / `4-full` | 工作树 clean；commit 已 push；远端 SHA 与本地一致 | 用未推送 commit 跑 full；amend 已被 run 引用的 commit |
| 同步 4090、交给他人/其他 Agent、跨机器继续 | 先 push 到持久远端 | 只靠 `scp` 或共享目录传代码当版本 |
| 完成一个可独立解释的行为变化、评估或报告 | 单独原子 commit（代码+测试+必要文档） | 一个 commit 混入多个实验或无关格式化 |
| 候选模型进 `pre_train` | 代码先合入 `main`；建 `promote/<task-key>-<run-id>`；过准入评估；写 `promotion.json`/`CURRENT.json`；打 `model/...` tag | 按编号最大、mtime 最新、W&B 状态或“最后一个文件”晋级 |
| 修改 `spec/` | `docs/` 分支；spec 与 `spec/README.md`、`agent-defaults.md` 路由、任务记录同一 commit；训练代码另 commit | 让 `spec/` 停留在未追踪状态 |

## 2026-10-29 分支核对结果

以下是 2026-10-29 复核时的事实快照，不是永久状态。以后判断分支仍须运行文末审计命令。

### 本地分支

| 分支 | 复核 tip | 实际包含的主要工作（按文件树核对） | 名称与内容是否相符 |
| --- | --- | --- | --- |
| `main` | `9eb7f76` | 27-dof velocity/tracking、YRP、`play --weld` 等稳定主线 | 相符；比 `origin/main` 多 6 个提交 |
| `feat/transition` | `76f6b28` | 历史 Down/Up transition 与分支策略文档 | 已完全被 `main` 吸收，可清理 |
| `feat/velocity_tracking` | `f4b6af8` | `Mjlab-Tracking-Flat-Pikachu-Walk` | 已完全被 `main` 吸收，可清理 |
| `task/pikachu-lite-locomotion` | `e3f33bb` | Lite tracking 与 distillation | 相符；比 `main` 多 7 个提交，是后续分支的祖先 |
| `task/pikachu-v03-locomotion` | `4fb5e18` | V03 locomotion、V031 T6 | 相符；比 `main` 多 55 个提交 |
| `feat/v031-symmetry` | `f1bcc86` | V031 Clip/Sym/SymClip/YawHuber、足底遥测 | 相符；比 `main` 多 74 个提交，无任何 V033 文件 |
| `feat/pikachu-v033-crawl-20261019` | `f1bcc86` | 与 `feat/v031-symmetry` 同 SHA；`git ls-tree` 中搜不到 `v033` | **不符**：只是 V031 分支的重复指针，不能用于恢复 V033 实验 |
| `feat/pikachu-v033-e1-full-20261020` | `9f50c8d` | V033 资产与配置（`pikachu_v033`、`_biped_e1`、`_crawl`、`_crawl_e1`）、E1 full 脚本与 provenance | 基本相符；只到 E0/E1 |
| `feat/pikachu-v033-e3-20261023` | `9f50c8d` | 与 E1 full 分支同 SHA；tip 中无 `pikachu_v033_crawl_e2/e3` | **不符**：E2/E3 只存在于当前未提交工作树 |

这组分支实际是一条逐步向前的祖先链，而不是互相隔离的实验分支：

```text
main
  -> task/pikachu-lite-locomotion
  -> task/pikachu-v03-locomotion
  -> feat/v031-symmetry == feat/pikachu-v033-crawl-20261019
  -> feat/pikachu-v033-e1-full-20261020 == feat/pikachu-v033-e3-20261023
```

因此，旧分支名不能用来恢复实验。恢复时必须从报告或 `run.json` 取得 Task ID、run ID、commit SHA
和 dirty patch；不得只 checkout 名字看起来最接近的分支，更不能把同名分支当作独立实验。

### 当前工作树（2026-10-29 整理后）

- 整理前 `git status -uall` 共 593 项；现已按代际拆分提交，已追踪文件没有未提交修改。
- 495 个文件入库（约 96 MB，主要是 V034/V035 的 STL 资产）；98 个约 170 MB 的实验视频、
  逐帧 CSV/NPZ 和重复 metrics 按“只提交文档/配置/报告”的决定保留在工作树、未追踪。
- 整理前状态由 `backup/pre-split-20261029`（指向 `9f50c8d`）保留；需要找回任何未入库内容时
  从该 ref 和工作树恢复。
- 整理后的代际分支：

| 分支 | 内容 | 提交数 |
| --- | --- | --- |
| `feat/pikachu-shared-tooling-20261029` | 共享框架、指标、viser、plot_logs、共享脚本和测试 | 1 |
| `exp/pikachu-v031-velocity-20261029` | V031 配置、对称性/课程、资产、测试与实验文档 | 1 |
| `exp/pikachu-v033-crawl-e2e3-20261029` | V033 E2/E3、transfer、诊断脚本与测试、实验记录 | 2 |
| `exp/pikachu-v034-velocity-20261023` | V034 资产、任务族、脚本/测试、报告 | 4 |
| `exp/pikachu-v035-velocity-20261028` | V035 资产、任务族、脚本/测试、报告、统一 registry | 5 |
| `docs/pikachu-experiment-archive-20261029` | `spec/`、实验索引、同步记录、pre_train 说明 | 2 |

- `main` 已 fast-forward 到文档分支 tip，包含全部源码、配置、测试、报告和 `spec/`。
  `origin/main` 尚未收到这些提交，恢复网络后应先推送并验证 SHA。

### 远端状态

复核时 `origin`（`git.finnoxcorp.com:2222`）和 `github` 的 SSH 均无法连接（被解析到
`198.18.x.x` 后连接关闭），`origin` 的真实 SHA **无法验证**。GitHub 的 HTTPS 仍可用，已用
`git ls-remote --heads https://github.com/Yueyuanh/mjlab.git` 核实下表 GitHub 分支；`origin`
相关行只能引用本地 remote-tracking 值，恢复网络后必须重新 `git fetch --prune` 和 `git ls-remote`
核对。

| 远端 ref | 本地记录 tip | 实际状态 |
| --- | --- | --- |
| `origin/main` | `76692ef` | 内网主线；本地 reflog 最后更新为 2026-09-14；比本地 `main` 少 6 个提交 |
| `origin/feature/response` | `e7f51c2` | 已是 `origin/main` 祖先，属于可清理旧远端分支 |
| GitHub `main` | `7bcd40b` | 旧公开/镜像主线，与当前内网开发历史明显落后 |
| GitHub `pikachu` | `5cf40dc` | 早期 Pikachu 调参历史，已被后续本地主线吸收 |
| GitHub `pikachu_transition` | `0de8449` | 早期 transition/collision 历史，已被后续本地主线吸收 |
| GitHub `wip/mjlab-batched-20261029` | `150abbc`（2026-10-29 23:01，HTTPS `ls-remote` 核实） | V031-V035、spec（不含 `git-management.md`）、实验证据与 `pre_train` 归档产物的批量备份；历史经过重写并清理过大文件，不是普通 PR 分支；本地无对应 remote-tracking ref |

在 GitHub `main` 完成正式迁移前，不得把 WIP 分支强推到 `main`，也不得把它当作可直接 merge 的
实验分支。本地 `main` 已比 `origin/main` 领先 6 个提交且约 6 周未推送，恢复网络后应优先把 `main`
推送到内网主线并验证 SHA。整理后本地 `main` 已领先 `origin/main` 约 100 个提交，推送前应确认
远端没有被他人更新。

### pre_train 现状

- 以上为 2026-10-29 快照。2026-11-18 复核：`spec/` 已有 20 个 tracked 文件；`pre_train/`
  已有 5 个 `promotion.json` / 5 个 `CURRENT.json`（V035/V036）。当前事实以 `git ls-files spec/`、
  `find pre_train -name promotion.json` 和 `CURRENT.json` 为准，不把本快照当永久状态。
- 历史目录保持原样；新晋级使用 `pre_train/rsl_rl/<robot>/<task>/<experiment>/<run-id>/` 结构，
  不追溯重排旧目录。

## 分支类型和命名

新分支必须从已更新的 `main` 或明确记录的依赖 commit 创建，使用以下一种类型：

| 类型 | 用途 | 格式 | 示例 |
| --- | --- | --- | --- |
| `task/` | 新 Task ID、机器人代际或长期任务族 | `task/<robot>-<task>` | `task/pikachu-v036-velocity-flat` |
| `exp/` | 一个可证伪训练假设或配置实验 | `exp/<robot>-<task>-eNN-<hypothesis>-<YYYYMMDD>` | `exp/pikachu-v035-walk-e06-arm-pose-20261029` |
| `feat/` | 与单个实验无关的共享框架/工具能力 | `feat/<area>-<capability>` | `feat/viser-video-overlay` |
| `fix/` | 已知缺陷修复 | `fix/<area>-<symptom>` | `fix/velocity-action-order` |
| `docs/` | 纯文档、报告或规范 | `docs/<topic>` | `docs/git-management-spec` |
| `promote/` | 将已评估模型晋级到 `pre_train` | `promote/<task-key>-<run-id>` | `promote/pikachu-v035-walk-e05-r02-26-10-29` |

约束：

- 全部使用小写 ASCII kebab-case；日期使用 `YYYYMMDD`。Task ID 和 run ID 保留其规范拼写写在 manifest，
  不依赖分支名编码全部信息。
- 禁止 `test`、`new`、`latest`、`best2`、`final-final` 等无法说明假设的名字。
- 分支名中的 `eNN` 必须与实验目录中的 E 编号一致。独立重复 seed 只增加 run 的 `R`，不新建分支。
- 一个实验在 sanity、smoke、pilot、full 之间晋级时沿用同一分支；只有代码、有效配置或核心假设改变
  才增加 E 并创建新 `exp/` 分支。

## 分支名与实际内容失配时

出现以下任一情况，先停手，不要基于该分支继续训练或写报告：

- 两个不同名字的分支指向同一 SHA；
- 分支名声称 `eNN`，但 tip 中没有对应 `eNN` 的配置、Task ID 或实验文档；
- 分支名声称的机器人代际/任务类型与 tip 文件树不符；
- 分支已被 `main` 完全吸收。

处置顺序：

1. 从 `run.json`、报告和 provenance 确认已有实验的真实身份，不假设分支名正确。
2. 若该分支只是另一实验的重复指针：删除本地指针；需要留痕时改名为 `archive/` 前缀并尽快删除，
   同时在实验索引记录旧名与新名。
3. 若正确内容还在工作树中：按“一个实验一个分支”从当前 `main` 拆出 commit，不要给错误分支改名了事。
4. 若提交从未推送：可以改名；若提交已被 run 引用或已推送：不改名、不 force-push，新建正确命名的
   `exp/` 分支指向同一 commit，并打 annotated tag 记录旧名到新名的映射。
5. 处理完成后更新本文档的核对结果节，写清日期、旧 tip 和新结论。

## 当前未提交工作的落盘顺序（2026-10-29 快照）

上面的工作树快照需要恢复可追溯性。按实验边界拆分，不要一次 commit 全部：

1. 共享代码、脚本、测试和 MDP 改动先落 `feat/` 或 `fix/` 分支。
2. V033 E2/E3 从 E1 分支拆出，各自落到对应的 `exp/` 分支；每个分支只含该 E 的代码、配置、
   测试和文档。
3. V034、V035 分别按实验文档建 `exp/` 分支，不共用 V033 分支。
4. `spec/` 单独用 `docs/` commit 提交，不与训练代码混合。
5. 每个分支在进入 smoke/pilot/full 前 push 并验证远端 SHA；不得把 165 项变更整体提交到
   `feat/pikachu-v033-e3-20261023` 后继续使用该名字。

## 什么时候创建新分支

以下情况必须在首次修改前创建分支：

- 新增/修改 Task ID、机器人资产、动作、观测、奖励、终止、课程、随机化或训练配置；
- 准备产生任何 smoke、pilot 或 full 训练；
- 修改共享框架，可能影响多个任务，或预计跨越一个以上原子 commit；
- 工作可能持续到下一工作日、需要远程 GPU、需要其他 Agent/人员接手；
- 晋级或替换 `pre_train` 模型；
- 当前改动不能保证 `main` 始终可训练。

只有同时满足以下条件时才可以直接提交到 `main`：纯拼写/链接/注释修正；不改变任务、配置、依赖、
产物或行为；可以在一个原子 commit 内完成；当前 `main` 与指定主远端已对齐。Agent 遇到不确定情况
默认创建分支。

创建分支前必须：

1. `git status --short` 确认工作树边界；不得把其他任务的 dirty 文件顺带带入新分支。
2. `git fetch origin --prune`，确认基线和远端角色；只允许 fast-forward 更新 `main`。
3. 依赖任务先合并到 `main`，再从更新后的 `main` 创建；禁止从已经完成的旧 task 分支继续长出新任务。
4. 不在 `mjlab/` 创建 `git worktree`（含 `.worktrees/`）。并行工作使用独立 clone 或串行推进，
   不得靠反复 stash 或在一个 dirty worktree 中切换实验。
5. 在实验根 README 和首个 run 的 `run.json` 记录 `branch`、`base_commit` 和 `code_commit`。

## 什么时候 commit

### 必须 commit 的节点

- 完成一个可独立解释、可测试的行为变化时；代码、对应测试和必要文档放在同一原子 commit。
- 若使用可选的 `2-smoke`，至少提交本次实验实际使用的任务代码与默认配置；它不是晋级门禁。
- 启动 `3-pilot` 或 `4-full` 前，工作树必须 clean，且 `run.json.code_commit` 指向当前 commit。
- 修复会改变训练语义的问题后，先标记旧 run 为 `invalid` 或记录协议差异，再新 commit、新 E/run；
  不得让旧 run 冒充使用了新代码。
- 完成独立评估、报告或模型晋级时使用单独 commit，不与新的训练行为改动混合。

`1-sanity` 是可选临时检查：若使用，允许 dirty 工作树，但必须在 run `config/` 保存 `git.patch`
和 status；这种 run 不能晋级 `pre_train`，产物可在检查后删除。训练进程启动后可以继续开发下一版本，但不得 amend 该训练引用的 commit，也不得把新代码
解释成正在运行的旧 run 的一部分。

### commit 内容和消息

- 一次 commit 只做一件事：例如任务行为、评估工具、报告证据、模型晋级分别提交。
- 不提交活跃 `logs/`、TensorBoard event、W&B cache、临时视频、中间 checkpoint、`.venv/`、`.sync/`、
  密钥或机器专属路径。
- 提交前执行与风险相称的测试；代码 commit 至少执行目标测试和 `make check`，合并前执行 `make test`。
- 建议消息格式：`<type>(<scope>): <imperative summary>`。训练语义变更在正文写 Task ID、实验 E、
  兼容性或失效的旧 run。
- 报告/数据原始字节需要保留 CRLF 或尾随空格时，使用哈希校验并记录例外，不为通过
  `git diff --check` 改写证据。

### 规范文件自身的版本控制

- `spec/` 和 `spec/templates/` 必须被 Git 追踪。`git ls-files spec/` 为空即视为治理故障：
  其他机器、4090 和远端都取不到规范，Agent 行为无法复现。
- 修改规范走 `docs/` 分支并单独 commit；正文、`spec/README.md` 索引、`agent-defaults.md` 路由和
  `governance.md` 版本记录必须同步。
- 规范引用的模板、校验脚本必须 tracked，禁止只存在于本地工作树。
- 2026-10-29 复核时 `spec/` 曾全部为 untracked；2026-11-18 已纳入版本控制（20 个 tracked 文件）。
  规范变更仍必须走 `docs/` 分支并推送，不能只停留在本地工作树。

校验：

```bash
git ls-files spec/ | wc -l          # 必须大于 0
git check-ignore -v spec/README.md  # 不应输出匹配规则
```

## 什么时候 push 到云端

`origin` 是当前内网集成主远端；GitHub 是外部备份/镜像，当前尚未完成 `main` 迁移。推送前先用
`git remote -v` 核对 URL 和角色，不凭远端名称猜测。

以下节点必须把当前分支推送到至少一个指定的持久远端，并验证远端 SHA：

- commit 将被 smoke、pilot、full、远程回放或评估引用之前；
- 同步到 4090、启动远程 GPU、交给其他 Agent/人员或跨机器继续之前；
- 每个可复现实验里程碑完成后，以及跨工作日停止工作前；
- 创建 PR、合并、打 run/model tag 或晋级 `pre_train` 前；
- 本地存在无法快速重建的重要提交时立即 push。

pilot/full 的 commit 必须在训练启动前推送。sanity 的短期探索可以不推；但一旦结果要进入报告、成为
比较基线或继续到下一阶段，就必须先提交并推送。

推送 GitHub 前额外检查：

- 无密钥、内网凭据、个人数据和不应公开的绝对路径；
- 单个 blob 小于 GitHub 100 MB；新 blob 应尽量小于 50 MiB，超出时使用批准的 LFS/对象存储并在
  Git 中保存 manifest 和 SHA-256；
- 不包含 TensorBoard event、全量训练日志、中间 checkpoint 或整个 `logs/`；
- 当前 GitHub `main` 未完成迁移时，只推同名工作分支或 `backup/`/`wip/` 分支，禁止 force-push main。

push 后不得只相信命令退出码，必须比较：

```bash
git rev-parse HEAD
git ls-remote <remote-or-url> refs/heads/<branch>
```

二者 SHA 必须一致。任何已被 pilot/full 引用的分支禁止 force-push。

## 合并、tag 和清理

- 分支合并前，确认测试通过、实验 README 状态已更新、失败结论也已归档。
- pilot/full 引用的 commit 必须在合并后仍可达。不要 squash 掉唯一可复现 commit；若必须 squash，
  先创建并推送 annotated tag：`run/<task-key>/<run-id>`，tag 消息记录 Task ID 和 run 路径。
- `4-full` 完成并写完报告后，应给训练代码 commit 打 run tag；晋级模型另打
  `model/<task-key>/<promotion-id>` tag。
- 分支合并并验证远端后删除本地和远端工作分支。已被 `main` 完全吸收的别名分支不得长期保留。
- 删除分支不等于删除实验；run、报告和 tag 仍须能把模型追溯到 commit。

## 什么时候将模型加入 pre_train

### 准入条件

模型只有同时满足以下条件才能从 `logs/` 晋级到 `pre_train/`：

1. 来源是 `4-full/<run>`，或按 [pre-train-corpus.md](pre-train-corpus.md) §4 记录的 `3-pilot` 例外；
   `config/run.json.status == "completed"`，最终/候选 checkpoint SHA-256 已记录。
2. 训练使用 clean、已推送 commit；有效 `agent.yaml`、`env.yaml`、启动命令和 seed 完整。
3. checkpoint 由预先声明的选择指标选出，不按编号最大、mtime 最新或训练 loss 最低自动选择。
4. 已完成固定协议的 nominal 评估；晋升事务已自动调用统一 disturbance evaluator（不是多 seed），
   双足使用 ±X，四足使用 ±Y 且默认前进 `0.3 m/s`，并使用任务原生 `fell_over` 判据；
   保留原始 metrics、汇总、720p 主视频和报告。
5. 与当前 `pre_train` incumbent 使用同一协议比较；主指标更优，且成功率、稳定性、动作/力矩限制等
   guardrail 无不可接受退化。若无 incumbent，必须达到任务预先定义的绝对门槛。
6. 明确标记 `simulation-candidate`、`hardware-review-passed` 或 `deployable`；仿真通过不能自动写成可部署。
7. 加载、play 和最终 ONNX 导出的一致性检查通过（ONNX 只在晋级事务中生成），模型所需代码已进入 `main`。

“最新”只表示最近完成或最近晋级，“最佳”表示在冻结协议和约束下胜出。新模型不优于 incumbent 时，
留在原 full run 和报告中，不得为了更新时间而覆盖 `pre_train`。

### 晋级目录和必备文件

历史目录不强制迁移。新晋级保持工具兼容的一层 task key 结构：

```text
pre_train/rsl_rl/<robot>/<task>/<experiment>/
├── CURRENT.json
└── <run-id>/
    ├── model_<iteration>.pt
    ├── promotion.json
    ├── config/
    │   ├── agent.yaml
    │   └── env.yaml
    ├── metrics/
    ├── report/
    ├── videos/              # 选中的证据视频
    └── exports/             # 晋级时导出的最终模型 ONNX
```

`<robot>` 用 snake_case；`<task>`/`<experiment>` 用 kebab-case；`<run-id>` 保持
`E<NN>-R<NN>-<YY-MM-DD>`。`CURRENT.json` 放在 `<experiment>/` 下。历史 `pikachu_v035/` 扁平目录
保留为 legacy，不追溯迁移。

`task_key` 仍作为晋级 ID 字段（kebab，例如 `pikachu-v035-velocity-flat-walk`），但物理路径使用
`<robot>/<task>/<experiment>/<run-id>`；`<run-id>` 沿用来源 full run，不得改成 `best`/`final`。

`promotion.json` 至少记录：Task ID、task key、source run、checkpoint 文件和 SHA-256、训练 commit、run tag、
有效配置哈希、评估协议版本、主指标和 guardrail、incumbent 对比、状态、晋级人/Agent 和时间。新晋级
从 [templates/promotion.json](templates/promotion.json) 生成，不删除字段。
`CURRENT.json` 只保存当前推荐 promotion 的相对路径、checkpoint SHA-256 和选择理由；它是显式指针，
不得由目录时间自动生成，结构使用
[templates/pretrain-current.json](templates/pretrain-current.json)。

晋级只复制最终选中的 checkpoint、晋级时导出的最终 ONNX、有效配置、主指标、精简报告和选中的证据视频
（主视频 / 混合命令视频 / `videos/README.md`，见 pre-train-corpus §5/§7）；不得复制整个训练目录、
TensorBoard、optimizer checkpoint 序列或重复视频。至少保留一个已知稳定的上一版本用于回滚，之后再按
容量和引用审计决定淘汰。

### 晋级 Git 流程

1. 先将加载该模型所需的代码合并到 `main`，从更新后的 clean `main` 创建 `promote/<task-key>-<run-id>`。
2. 复制允许产物并逐文件计算 SHA-256；生成 `promotion.json` 和更新 `CURRENT.json`。
3. 更新 `docs/task_lineage.md` 的 Pretrain、Status 和 Task ID 映射；需要时更新 changelog。
4. 用 `pre_train` 路径重新执行加载/play/固定短评估，确认复制后结果和哈希不变。
5. 做 blob 大小、忽略文件、密钥和绝对路径审计；模型晋级使用独立 commit。
6. push promotion 分支，review 后合并；创建并 push `model/<task-key>/<promotion-id>` annotated tag。
7. 确认 `main`、tag、`CURRENT.json` 和远端 SHA 一致后，才可把它称为当前推荐模型。

下列对象禁止晋级：sanity/smoke/pilot checkpoint、仍在写入的 checkpoint、无独立评估的最后一个文件、
只有 W&B 链接的模型、依赖未合并 dirty patch 的模型、评估协议不可比的“看起来更好”模型。

## 每次任务的最小检查表

开始：

```bash
git status --short
git remote -v
git branch -vv
git fetch origin --prune
```

训练前：

```bash
git status --short                       # pilot/full 必须为空
git rev-parse HEAD
git branch --show-current
git ls-remote --heads origin "$(git branch --show-current)"
```

收尾：

```bash
git log --oneline --decorate -10
git branch --merged main
git status --short
```

发现“多个分支同 SHA”“分支名声称 E3 但 tip 只有 E1”“branch 已被 main 吸收”时，应先更新实验索引并
清理别名，不再从错误分支继续开发。
