# 上游来源和修改记录

DuckGesture 复用了 Kazuhito00 的 `hand-gesture-recognition-using-mediapipe`。上游 README 的作者署名为高橋かずひと，原始引用元数据保存在 [CITATION.cff](../CITATION.cff)。引入版本为 [19311a68b16b42d3ee89e505e3f185693dbd7147](https://github.com/Kazuhito00/hand-gesture-recognition-using-mediapipe/tree/19311a68b16b42d3ee89e505e3f185693dbd7147)，遵循 [Apache License 2.0](../LICENSE)。

- 原样引入 `model/`、`utils/`、两个训练 Notebook、许可证及引用文件。模型目录包含上游 CSV 样本和标注、训练检查点及 TFLite 模型。
- `app.py` 沿用上游流程。DuckGesture 修改了程序窗口名、摄像头失败提示与退出行为、跟踪阈值参数类型，修复了关键点归一化的除零边界，并跳过长度不足的动态训练样本。
- DuckGesture 新增 Python 环境配置、启动脚本及中文文档。上游 Dockerfile 使用较早的依赖版本，第一阶段直接采用本地 Python 环境启动。

[上游英文 README](https://github.com/Kazuhito00/hand-gesture-recognition-using-mediapipe/blob/19311a68b16b42d3ee89e505e3f185693dbd7147/README_EN.md)
