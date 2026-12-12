# 脚本索引

- `tools/build_framework.py`：从指定 mjlab_pikachu 基线复制核心依赖与两个父模型；用于首次构建，已有文件时不覆盖。
- `pipelines/run_force_follow.sh`：启动能力 A 的完整后台监督流程。

- `tools/check_interactive_play.py --mode crawl|biped`：检查 GPU 施力、力源切换、重置和数值记录。
- `tools/check_closed_loop.py --mode crawl|biped`：GPU 检查 actor 估计命令、独立真值奖励与局部 reset。
- `python -m pikachu_uniforce.cleanup`：生成限定 V038 的冗余产物清单；`--apply` 按清单执行。
