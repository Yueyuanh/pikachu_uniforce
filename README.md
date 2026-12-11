# Pikachu UniForce

基于 mjlab_pikachu V038 的独立外力跟随训练工程。源码和全部新日志位于本仓库。

入口：[研究计划](docs/README.md)、[能力 A 实施规范](spec/force-follow.md)。

本机复用已有 `.venv`，运行时 `PYTHONPATH=src uv run --no-sync ...`，优先加载本仓库框架。
父模型保存在本地 `inputs/{biped,crawl}/`；源路径在 `source.json`。模型与日志不推送 Git。
