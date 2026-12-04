# DuckGesture

DuckGesture 是面向机器鸭的手势交互项目。第一阶段复现上游单手识别、摄像头画面叠加、键盘采集标注和模型训练。窗口会显示帧率、手部骨架和分类结果，作为后续开发的基线。

## 在 Windows 启动

使用 Windows x64 和 [Python 3.11 64 位](https://www.python.org/downloads/windows/)。在 PowerShell 中进入仓库根目录，执行：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\run.bat
```

这些命令直接使用虚拟环境内的 Python，无需激活 PowerShell 脚本。初次安装需要联网下载依赖。若摄像头打不开，先在 Windows 设置中允许桌面应用访问摄像头，退出占用摄像头的其他软件，再试 `.\run.bat --device 1`。按 `Esc` 退出。用 `--help` 查看分辨率和检测阈值等参数。

## 在 Linux 启动

Linux x86-64 同样使用 Python 3.11，工作站需有桌面会话、系统 OpenGL 库和可访问的摄像头。

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
./run.sh
```

## 项目怎么工作

1. **视觉感知**。OpenCV 读取并镜像摄像头画面，MediaPipe Hands 估计一只手的 21 个关键点。
2. **静态分类**。将关键点转换成相对手腕的二维坐标，再按最大绝对值缩放。TFLite 分类器使用这 42 个数识别 `Open`（张手）、`Close`（握拳）和 `Pointer`（指向）。
3. **动态分类**。仅在静态结果为 `Pointer` 时记录食指尖的像素坐标，其余帧写入零坐标。窗口保留最近 16 帧，减去首帧位置并按画面宽高缩放，得到 32 个数。模型预测 `Stop`（轨迹静止）、`Clockwise`（顺时针）、`Counter Clockwise`（逆时针）或 `Move`（移动），再对近期预测做多数投票。
4. **演示和采样**。`app.py` 负责串联模型、绘制画面和按键记录。第一阶段的输出是视觉分类结果，交互决策和机器人控制留待后续实现。

| 目标手势 | 第一阶段基线与差距 |
| --- | --- |
| 勾动食指 | 弯曲时可能掉出 `Pointer`，单个食指尖也无法可靠区分屈伸与整只手的位移。 |
| 左右挥手 | 张掌时会填入零坐标。即使用指向姿势横向移动，`Move` 也只表示一般移动，没有往返挥手类别。 |
| 竖起手掌 | `Open` 可作为候选特征。需进一步确认掌面朝向、静止时间，并区分挥手。动态类 `Stop` 表示轨迹静止。 |
| 竖起大拇指 | 需要增设类别并采集正例和容易混淆的反例。 |

## 采集和训练

训练工具按需安装。在仓库根目录执行：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-training.txt
```

为保留原始数据和模型，建议在独立副本中采集和训练。以下 PowerShell 命令把所需文件复制到一个新建的目录：

```powershell
New-Item -ItemType Directory -Path training-workspace -ErrorAction Stop
Copy-Item app.py, model, utils, keypoint_classification.ipynb, point_history_classification.ipynb -Destination training-workspace -Recurse
Set-Location training-workspace
..\.venv\Scripts\python.exe app.py
```

Linux 可在仓库根目录执行 `mkdir training-workspace && cp -r app.py model utils *_classification.ipynb training-workspace/`，然后进入该目录，用 `../.venv/bin/python app.py` 启动。

- 聚焦摄像头窗口，按 `k` 进入静态采集，再按主键盘的 `0`–`9` 写入一条记录。已有标签顺序是 `0 Open`、`1 Close`、`2 Pointer`。数据写入 `model/keypoint_classifier/keypoint.csv`，每行是类别 ID 加 42 个特征。
- 按 `h` 进入动态采集。按 `0`–`9` 将已有的 16 帧窗口写入 `model/point_history_classifier/point_history.csv`，每行是类别 ID 加 32 个特征。默认请保持指向姿势，在轨迹填满后按键。现有标签 ID 是 `0 Stop`、`1 Clockwise`、`2 Counter Clockwise`、`3 Move`。
- 按 `n` 回到普通识别。要增加类别，给新样本分配连续的 ID，保持从 0 开始，并同步更新对应 Notebook 的 `NUM_CLASSES` 与同目录 `*_label.csv`。标签文件每行一个名称，第 1 行对应 ID 0。
- 退出摄像头程序，在 **training-workspace** 中执行 `..\.venv\Scripts\python.exe -m jupyterlab`（Linux 用 `../.venv/bin/python -m jupyterlab`）。打开对应的分类 Notebook，选择 Python 3 内核并从上到下执行。Notebook 读取特征和标签、按 75%/25% 划分、训练小型多层感知机（MLP）、绘制混淆矩阵，并在副本里写入 HDF5 检查点和 TFLite 模型。动态 Notebook 还保留可选 LSTM 分支，第一阶段使用默认 MLP。
- 重启副本中的 `app.py`，确认它读取新导出的 TFLite 模型及对应标签。正式比较效果时，另留整段录制或不同人的数据作测试，相邻帧或重叠轨迹随机切分可能使分数偏高。

## 结构与开源复用

| 位置 | 用途 | 来源 |
| --- | --- | --- |
| `app.py` | 摄像头、预处理、采样、推理和绘制 | 上游主体，DuckGesture 做少量运行与采样修复 |
| `model/keypoint_classifier/` | 静态分类器、预训练模型、标签与样本 | 上游 |
| `model/point_history_classifier/` | 动态分类器、预训练模型、标签与样本 | 上游 |
| `utils/`、`*_classification.ipynb` | 帧率统计、训练和 TFLite 导出 | 上游 |
| `requirements*.txt`、`run.bat`、`run.sh`、中文文档 | Python 环境、启动和操作说明 | DuckGesture |

上游作者、版本、改动说明和授权见 [上游来源](docs/upstream.md)、[引用信息](CITATION.cff) 和 [Apache 2.0 许可证](LICENSE)。

## 第一阶段验收

1. **安装和演示**。按安装说明启动，显示镜像画面和 FPS。用一只手轮流张开、握拳和指向，确认骨架与分类文字随动作变化。保持指向并移动食指，观察轨迹和动态标签。
2. **采集与标注**。在副本中分别用 `k`、`h` 采一条样本。检查 CSV 末行的类别 ID，确认静态有 43 列、动态有 33 列。切回 `n` 后按数字不应写入。
3. **训练与推理**。运行两个 Notebook 的默认流程，确认各自写出 TFLite 并完成 Notebook 末尾的推理单元。重启副本程序，用新模型重复摄像头演示。

## 第二阶段建议

1. 先定义四个手势的开始、结束和容易混淆的动作。采集多人、左右手、不同角度和光照的数据，同时录入普通抬手、指向、移动等负例。
2. 保留 MediaPipe，新增带时间戳的短序列。用食指关节角度及相对手掌的运动识别勾指，用掌心横向位移和反转次数识别挥手，用掌面朝向及维持时间区分停止手势，用静态关键点训练竖拇指类别。按人或录制会话划分测试集，记录各类召回率、误触发次数和响应延迟。
3. 将关键点、分类结果和交互事件分开。先用日志验证「召唤、问候、停止、反馈」四种事件的去抖与优先级，测试手离开画面和连续挥手等情况。取得真机文档后，再评估 ROS 2 接入、边缘设备性能，以及停止优先和超时策略。

## 第二阶段自定义手势

使用独立的 `gestures.bat` 入口录制五类手势，按人员划分数据并训练自己的模型。详见[采集、训练、事件输出和验收说明](docs/phase2.md)。

## 第三阶段 · 虚拟机器鸭会议演示

在已配置好的 Windows 项目目录双击 `demo.bat`，或在 PowerShell 中执行 `.\demo.bat`。默认加载仓库中的 `gesture-model/v2.npz`，使用摄像头 0。左侧显示镜像画面和手部骨架，右侧显示虚拟机器鸭。窗口支持缩放，按 Esc 退出。首次安装请先完成本页的 Windows 环境配置。

- 用一只手连续入镜约 1.2 秒，待 TRACKING 出现后做动作。勾指让鸭子向前走近，挥手让它抬翼问候，竖掌让它停在当前位置，点赞让它摇摆并浮出爱心。平时有呼吸起伏，停止状态保持至下一条有效指令。
- 屏幕下方显示模型预测、置信度、视觉处理 FPS、执行状态及最近三条事件。默认置信阈值为 0.8，候选需持续约 0.18 秒；松开或低于阈值约 0.4 秒可重新触发同一动作。摄像头选择和阈值可通过 `.\demo.bat --device 1 --threshold 0.8` 调整。
- **模拟验收**：执行 `.\demo.bat --simulate` 循环播放模拟指令，核对四种动画、停止和日志。模拟模式无摄像头输入，FPS 显示 0。自动化测试使用 `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`（全套测试使用第二阶段训练依赖）。
- **真实摄像头验收**：用默认入口观察关键点跟随、丢手后的窗口重新积累和现场 FPS。分别演示四种动作，在走近或摇摆时竖掌，检查能否中断并保持停止。持续挥手时检查重复触发，再松手并重新挥手。请在会场光照和投影分辨率下记录误触发、漏识别和响应延迟。
- `duckdemo/vision.py` 复用第二阶段特征与推理器，`Interaction` 复用置信过滤和去重逻辑。执行器接收 `execute(action, now)`，当前实现为 `VirtualDuck`。真机接入可独立实现此接口。
