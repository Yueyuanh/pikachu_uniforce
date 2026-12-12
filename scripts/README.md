# 脚本索引

- `tools/build_framework.py`：从指定 mjlab_pikachu 基线复制核心依赖与两个父模型；用于首次构建，已有文件时不覆盖。
- `pipelines/run_force_follow.sh`：启动能力 A 的完整后台监督流程。

- `tools/check_interactive_play.py --mode crawl|biped`：检查 GPU 施力、力源切换、重置和数值记录。
