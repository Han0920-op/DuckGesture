# V4 实验一：挥手与竖掌的离线分析

在 Windows 项目根目录运行。已有训练环境可直接使用；如缺少 pandas 或 matplotlib，使用原有的 requirements-training.txt 安装依赖。

```powershell
.\.venv\Scripts\python.exe -m gestures.analyze_motion --data .\gesture-data --model .\gesture-model\v3.npz
```

每次在 `analysis-reports` 下新建目录。脚本只读 wave 和 palm_stop 子目录，用样本内部的 session 分组。day2 进入验证组，其他场次进入训练组。报表计数仅覆盖这两个真实标签。V3 缺失时仍可分析动作分布，控制台会提示跳过预测。

## 如何读结果

- `sessions.csv` 和 `splits.csv` 分别按场次和数据划分给出样本数、有效值数、均值、样本标准差、中位数及极值。`distributions.png` 并排显示训练组和 day2 两类动作的箱线图与逐样本散点。空组没有散点。
- `samples.csv` 每行对应一个原始 NPZ。取与模型相同的末尾 1.2 秒，插值为 24 帧，按窗口内腕点到中指掌指关节距离的中位数换算掌长。掌心取点 0、5、9、13、17 的均值。
- **水平幅度**是掌心 x 坐标极差；**累计距离**是掌心在画面平面逐步移动距离之和；**平均速度**是累计距离除以 1.2 秒，因此这两列在固定时间窗内成正比。单位分别为掌长、掌长、掌长/秒。
- **换向次数**按水平轨迹计算。从极值反向走过 0.10 掌长才确认一次换向，首次确立方向不计。可用 `--reversal-threshold` 调整这个分析参数。**手掌方向变化幅度**取腕点到食指、小指掌指关节向量的叉积作为三维掌面法向，计算任意两个有效帧间最大夹角（度）。跳过近共线帧，有效帧不足两个时留空。相对深度抖动也可能放大该角度。
- `day2_errors.csv` 列出这两类验证样本被 V3 判错的全部记录，预测可为现有五类中的任意一类。`examples.csv` 每种「真实类→预测类」选置信度最高的三条（不足三条则全部列出），附文件路径和五项运动量。置信度并列按路径排序。模型存在且有 day2 样本时，只有表头表示未发现该范围的误判。这里使用原始 V3 特征与分类器，不使用实时去重门限。
- 优先在 samples.csv 中比较 day2 内正确识别的 wave、误判成 palm_stop 的 wave 和真实 palm_stop，再对照训练场次分布。由此提出下一轮假设；如果用 day2 挑选特征，最终效果应再用独立场次验收。

## 实验二：仅追加水平幅度

从 Windows 项目根目录执行。使用训练环境和原来的 gesture-data；运行前确认 v3.npz 是以相同训练集训练的基线。旧模型文件仅记录特征格式，无法仅凭其内容核验训练样本来源。

```powershell
.\.venv\Scripts\python.exe -m gestures.v4 train
.\.venv\Scripts\python.exe -m gestures.v4 compare --v3 .\gesture-model\v3.npz --v4 .\gesture-model\v4.npz
```

第一条命令仅在非 day2 样本上拟合标准化器和平衡类别权重的逻辑回归。第 2089 维是 24 帧掌心水平坐标（单位为掌长）的最大值减最小值。V4 默认写入新文件 v4.npz，已有同名文件时请用 `--v4` 指定新路径。第二条命令对同一批 day2 序列分别执行两个模型，按 labels 顺序输出五类混淆矩阵（行是真实类）、各类召回率和总体准确率。先核对训练/验证数及各类 support，再比较 wave_to_palm_stop 和 none_to_command 的数量和比例；分母分别为真实 wave 和真实 none 的样本数。none_to_command 衡量离线窗口误分类，实际事件误触发还受既有置信度和去重规则影响。

可用 `.\demo.bat --model .\gesture-model\v4.npz` 在 Windows 上单独试用候选模型。
