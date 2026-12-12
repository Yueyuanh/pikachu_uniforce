# UniForce 交互播放

在工程根目录 `uniforce/pikachu_uniforce` 运行：

```bash
PYTHONPATH=src uv run --no-sync python -m pikachu_uniforce.play --mode crawl
PYTHONPATH=src uv run --no-sync python -m pikachu_uniforce.play --mode biped
```

默认四足地址 http://127.0.0.1:8080 ，双足地址 http://127.0.0.1:8081 。后台服务已占用端口时直接打开网页；手动启动前先停止对应服务。

默认从 `logs/operations/status.json` 的显式 run 指针和该 run 的 `metrics/selection.json` 加载。当前 E04 四足选择 `model_750.pt`，双足选择 `model_2999.pt`，均为未通过完整验收的诊断模型。每个 run 的 README 保存对应精确命令，可用 `--run-dir`、`--checkpoint` 明确选择，`--source estimated` 切换启动时输入。

机器人表面按住左键拖动：像抓住一根小弹簧，拉得越远，力越大；默认上限 5 N。松手撤掉外力，导纳速度响应逐步衰减。橙色箭头显示施力方向，点力和对应力矩施加到抓住的 link。空白处拖动可调整相机。

侧栏“力输入来源”选择仿真真实力或估计器的力。两者经过同一导纳，输出行走网络使用的速度。切换时默认重置机器人，便于从相同姿势比较；“模型与播放”可展开修改此选项、暂停、重置和选择 checkpoint。估计器只读取机器人状态和名义动力学，当前使用躯干挂点；拖动头部或手臂可用于检查泛化。

“默认行走速度”的初始 vx/vy 都为零。滑块和最终目标范围自动读取父模型的 `inputs/<mode>/config/env.yaml`：双足 vx [-0.6, 0.8]、vy [-0.5, 0.5]，四足 vx [-0.15, 0.5]、vy [-0.08, 0.08]，单位 m/s。这两套 inputs 的父权重、配置和来源记录随 GitHub 仓库提交，读取路径相对于当前工程 ROOT。外力导纳增量保留当前训练的响应上限。设 vx=0.10 m/s，机器人开始向前走，再向后拉，可观察阻挡效果。最终目标速度是默认速度与外力响应相加后限幅；“默认速度归零”恢复只跟随外力的操作。清除外力、重置与切换力源保留默认速度设置。机器人姿态或策略能力可能限制实际移动，实际表现看实测速度。

实时读数包含施加力、估计力、采用力的大小（N），默认速度、外力速度变化、最终目标和实测水平速度（m/s）。展开“分量与方向”可看 vx/vy 的正负方向，wz 单位为 rad/s。“Actual RT”是仿真时间与现实时间之比，1.00× 表示一秒仿真用一秒现实时间。

每次播放将精确模型、来源、代码状态保存到 `evaluation/play/<session>/session.json`；事件在同目录 `events.jsonl`，最新数值在 `live.json`。每个控制步的力和速度（含大小）写入 `metrics/play_<session>.csv`。训练和报告生成时都会添加播放入口。

本机后台播放使用 `configs/pikachu-uniforce-play@.service`，退出 VS Code 后继续运行；无人连接时停止仿真推进，保留服务等待连接。用户 linger 已开启。

```bash
systemctl --user status pikachu-uniforce-play@crawl.service pikachu-uniforce-play@biped.service
systemctl --user restart pikachu-uniforce-play@crawl.service
systemctl --user stop pikachu-uniforce-play@biped.service
```

服务输出在 `logs/operations/play_crawl.log`、`play_biped.log`。程序异常时 systemd 有限重启。复制工程到其他机器时，先修改 service 中的本机路径并安装到用户 systemd 目录。

交互功能的 GPU 检查命令：

```bash
PYTHONPATH=src uv run --no-sync python scripts/tools/check_interactive_play.py --mode crawl
PYTHONPATH=src uv run --no-sync python scripts/tools/check_interactive_play.py --mode biped
```
