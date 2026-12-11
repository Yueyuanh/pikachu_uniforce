# 视频录制规范

本规范是 mjlab 评估视频的唯一录制口径。其他规范只引用本文件，不得另行定义互相冲突的帧率、
时长、视角或命令覆盖要求。视频用于行为复核，机器可读时序与汇总指标仍是结论证据源。

## 时间基准

- 正式视频按 **1.0x 仿真时间**编码，不按录制机器上的交互播放速度编码。每一秒视频必须对应一秒
  仿真时间，禁止用 `setpts`、改容器 FPS 或重复/丢弃帧把策略表现人为加速或减速。
- metadata 必须记录 `physics_dt_s`、`decimation`、`control_dt_s`、请求 FPS、有效 FPS、总控制步、
  总视频帧数和录制仿真时长。存在 `.recording.json` 时，每帧至少绑定 `video_frame`、`sim_step`、
  `sim_time_s` 和 `video_time_s`。
- locomotion 正式视频默认且优先使用 **50 FPS**。`control_dt_s = 0.02 s` 时每个控制步写一帧；
  其他控制频率必须使用确定性的时间采样，并在 manifest 中给出映射。任一帧的
  `|video_time_s - sim_time_s|` 不得超过一帧周期。10/25 FPS 仅允许作为显式标记的诊断录像，
  不得作为交付或评估证据。
- `play` 的状态栏 `Actual RT` 是交互显示实际达到的实时倍率。渲染或策略推理超时会使它低于
  `Target RT = 1.0x`，此时交互画面比规范视频慢，不代表规范视频被加速。报告比较观感时必须同时
  记录 `Actual RT`，不能据此修改正式视频时间轴。
- **每个独立 nominal MP4 的时长必须大于 0 且不超过 20.0 秒**。固定命令默认 10 秒；覆盖型
  随机/混合命令推荐 12-18 秒。需要更长观察时拆成多个有独立协议和文件名的片段。V035 组织形式的
  抗干扰 `L1`–`L4/video.mp4` 是多种施力时长的顺序证据包，可以超过 20 秒；其中每个 case 仍必须
  小于 20 秒，并在 `summary.json` / `metrics_full_metadata.json` 中记录 case 边界，禁止把连续长时
  仿真伪装成多个独立 reset。

## 画面与编码

- 使用 mjlab `ManagerBasedRlEnv(render_mode="rgb_array")` 和 MuJoCo renderer。
- 主视频统一为 H.264、1280x720、50 FPS、`yuv420p`，第三人称斜侧视角：azimuth 45 度、
  elevation -15 度、跟踪 `base_link`。四足、爬行、双足和直立使用相同主视角。
- 诊断可补充侧视或正视视频，但不能替代斜侧主视频；视角必须写入 metadata 和 README。
- 速度 overlay 只显示 `vx`、`vy`、`wz`，命令为虚线、实测为实线，并与控制步同步。命令和实测
  使用同一 body/heading frame；`vx/vy` 单位为 m/s，`wz` 单位为 rad/s。
- overlay 使用 3-5 秒滚动窗口，宽不超过画面 30%，高不超过 32%，边距至少 16 px，不得遮挡机器人。
- 录制必须按 1.0× 仿真时间编码，并与正常 `play` 的仿真时间一致；不得因录制循环快于实时而
  改变视频时间轴。录制脚本默认 50 FPS。

## 命令覆盖套件

每个 locomotion `4-full` 最终 checkpoint 至少生成以下三类视频，使用相同 checkpoint、seed、
相机、renderer 和禁用训练随机化的评估配置：

1. **固定命令单项**：每条从 reset 开始，保留独立 MP4、CSV 和汇总 JSON。矩阵固定使用四项：前进
   30%、前进 70%、后退 50%、前进 50% + 正向转向 50%。百分比均相对该轴对应方向的有效速度上限：
   前进取 `forward_max`，后退取 `backward_min` 并保留负号，转向取正向 `yaw_max`；不能跨任务硬编码。
   规范的前进/后退 80% 两档指标仍按 [evaluation-curves.md](evaluation-curves.md) 另行保存。
2. **速度/方向矩阵**：用上述四条同 FPS、同分辨率、同帧数、同仿真时长的原视频拼成带标签的
   2x2 视频。标签至少包含 case 名和 `(vx, vy, wz)`；拼接不得改变任一输入的播放速度。矩阵是索引，
   不能替代独立视频和数值文件。
3. **覆盖型随机命令**：使用固定 seed 的分层随机 schedule，而不是只依赖一次均匀随机抽样。单个视频
   内必须实际覆盖正/负 `vx`、正/负 `vy`、正/负 `wz`、至少一个多轴斜向命令和站立；命令切换间隔
   建议 1.5-3 秒。保存 schedule、命令切换事件、逐帧映射、CSV、分段统计和 MP4。

策略在某个方向跌倒或跟踪失败时必须保留原片和指标并标明失败，禁止只挑成功方向组成矩阵。

## 目录与命名

- nominal 的 CSV/JSON/`.recording.json`/`.summary.json` 放在 `metrics/`，视频统一放在
  `evaluation/video/`，与数据分开目录。晋升抗干扰套件按
  [pre-train-corpus.md](pre-train-corpus.md) 保存在 `evaluation/disturbance/` 的自包含 level 目录。
- 视频文件名固定为 `<test_type>__<data_stem>.mp4`：`fixed` 固定命令、`random` 分层随机、
  `matrix` 2x2 拼接、`disturbance` 抗干扰。数据 stem 不变；视频前缀用于分类，dashboard 按
  “前缀 + stem”关联。
- 不建 `video-suite/` 子目录；测试种类由文件名前缀表达。视频编码参数、协议和 SHA-256 写入
  `evaluation/video/README.md`。
- manifest 至少记录 Task ID、checkpoint 相对路径与 SHA-256、seed、有效命令范围、schedule、相机、
  renderer、时间基准、每个产物相对路径和 SHA-256。

## 自动校验

交付前必须用 `ffprobe` 对每个 MP4 校验：

- codec 为 H.264，分辨率为 1280x720，帧率精确为 50/1；
- `nb_frames / 50` 与容器 duration 一致，且 duration 不超过 20.0 秒；
- 期望帧数与录制仿真时长相符，逐帧映射误差不超过一帧；
- 首、中、末帧非空，机器人未被裁切，overlay 和标签不互相遮挡；
- 视频 SHA-256 已写入 manifest，README 给出完整可复现命令。

矩阵还必须校验所有输入的 FPS、帧数、分辨率和时长一致。任何校验失败都应终止发布，不能只在
README 中声明例外后继续把视频标为规范产物。
