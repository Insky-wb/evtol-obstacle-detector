# eVTOL 障碍物检测 （YOLOv8n）

面向 eVTOL 着陆区/低空场景的轻量障碍物检测 demo：合成数据集 → YOLOv8n 训练 → 推理可视化 → ONNX / TensorRT 导出与延迟基准，覆盖从训练到机载部署评估的完整链路。

## 0. 整体流程

```txt
生成合成数据集          训练模型                     推理验证               导出与基准
make_dataset.py  →  train.py  →  runs/.../best.pt  →  predict.py  →  ONNX / TensorRT
(240+60 张图)       (30 epochs)     (6.5 MB)           (标注图)        (延迟对比)
```

每一步都会在 `runs/` 下留下产物，可以随时停下检查。

## 1. 环境准备

要求：Ubuntu（本机 26.04）、NVIDIA 驱动 ≥ 545（本机 620.73.04）、约 8 GB 空闲磁盘。

```bash
cd xxx/evtol-obstacle-detector

# Python 3.12 虚拟环境（PyTorch 暂不支持 Python 3.14）
uv venv --python 3.12 .venv

# PyTorch CUDA 12.8 版 + Ultralytics
uv pip install --python .venv/bin/python torch torchvision \
  --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python ultralytics "lap>=0.5.12"

# 部署链（注意 onnxruntime-gpu 必须用 1.22.0，见 FAQ）
uv pip install --python .venv/bin/python onnx onnxslim "onnxruntime-gpu==1.22.0" tensorrt-cu12

# 验证 GPU 可用
.venv/bin/python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

本机验证过的版本组合：

| 组件 | 版本 | 说明 |
|---|---|---|
| CPU / GPU | i9-14900HX / RTX 4060 Laptop 8 GB | |
| Python | 3.12.16 | `uv` 管理 |
| PyTorch | 2.11.0+cu128 | CUDA 12.8 |
| Ultralytics | 8.4.230 | 训练/推理框架 |
| ONNX / onnxslim | 1.21.0 / 0.1.99 | 模型交换格式 |
| onnxruntime-gpu | **1.22.0** | CUDA 12 构建；更高版本需要 CUDA 13 |
| TensorRT | 11.5.0.63 | 强类型网络 |

## 2. 如何跑出来

```bash
cd xxx/evtol-obstacle-detector
source .venv/bin/activate
```

### 第 1 步：生成数据集

```bash
python scripts/make_dataset.py
```

脚本用代码"画"出俯视视角的着陆区场景（草地/泥地/混凝土背景、滑行线、停机坪圆标），再随机摆放 1–4 个障碍物并自动写标注。**不需要下载任何数据**，固定随机种子，结果可复现。

产物结构（YOLO 标准格式）：

```txt
datasets/evtol_obstacle/
├── data.yaml                  # 告诉训练器数据在哪、有哪些类别
├── images/train/  240 张 .jpg
├── labels/train/  240 个 .txt
├── images/val/     60 张 .jpg
└── labels/val/     60 个 .txt
```

两个关键文件长这样：

`data.yaml`：

```yaml
path: xxx/evtol-obstacle-detector/datasets/evtol_obstacle
train: images/train
val: images/val
names:
  0: person
  1: vehicle
  2: barrier
```

`labels/train/train_0000.txt`（每行一个目标，一张图对应一行张量）：

```txt
0 0.524219 0.024219 0.160938 0.029687
```

5 个数的含义：`类别编号 中心x 中心y 宽 高`，后四个都是**除以图片宽高后的 0–1 比例**，与图片分辨率无关。自己标注真实数据时，按这个格式准备即可。

### 第 2 步：训练

```bash
python train.py --epochs 30
```

脚本内部做的是"加载预训练权重 → 在训练集上迭代 30 轮 → 每轮在验证集上打分 → 保存最好的权重"（原理见第 3 节）。

产物（`runs/train/evtol_yolov8n/`）中最重要的是：

- `weights/best.pt`：验证集表现最好的权重，**后续推理和导出都用它**

### 第 3 步：推理验证

```bash
python predict.py
```

加载 `best.pt`，对 60 张验证图逐张检测，把画了框和类别/置信度的结果图存到 `runs/predict/val/`。打开几张看看框得准不准，这是判断"模型到底学没学会"最直观的方式。

对连续画面，可以加 `--track` 启用 ByteTrack：

```bash
python predict.py --source video.mp4 --track --trail-length 30
python predict.py --source 0 --track  # 本机摄像头；也可把 0 换成 RTSP 地址
```

跟踪视频会保存到 `runs/predict/track*/`。检测框会显示跟踪 ID、类别和置信度，轨迹连接最近 30 帧内同一 ID 的框中心。轨迹是图像中的像素路径，不是实际飞行坐标。跟踪模式的默认检测阈值为 0.10，普通检测仍为 0.25；可用 `--conf` 覆盖。

### 第 4 步：导出部署格式并测延迟

```bash
python scripts/export_edge.py --batch 1
```

依次完成：

1. 导出 FP32 ONNX（`runs/export/best_b1.onnx`，约 12.8 MB）——通用部署格式
2. 用同一套输入基准测试 PyTorch / ONNX Runtime 的延迟
3. 再导出 FP16 ONNX（约 6.4 MB），用 TensorRT 编译成显卡专用 engine（约 57 MB）
4. 汇总所有运行时的延迟到 `runs/export/benchmark.json`

## 3. 训练到底在做什么

### 3.1 从预训练权重开始（迁移学习）

`train.py` 里的 `YOLO("yolov8n.pt")` 会下载一个已经在 COCO 数据集（80 类日常物体）上训练过的模型。它已经学会了"什么是边缘、形状、纹理"，我们只需要用 240 张图告诉它："在俯视场景里，长这样的人是障碍物。" 这比从零训练快几个数量级。

`n` 代表 nano，是最小的 YOLOv8（3.13 M 参数，8.6 GFLOPs），选它是为了贴合**机载/边缘设备**的算力约束。想更准可以换 `yolov8s.pt` / `yolov8m.pt`，代价是更慢、显存更大。

### 3.2 一个 epoch 里发生了什么

1. **前向传播**：把 batch 张 640×640 图送进网络，输出每个位置的类别概率和边界框
2. **算损失**：和目标框对比，得到三部分损失
   - `box_loss`：框的位置/大小差多少（CIoU 损失）
   - `cls_loss`：类别判断对不对
   - `dfl_loss`：框边界精细化的分布损失
3. **反向传播**：按损失调整网络参数
4. **验证**：在 60 张没参与训练的图上跑一遍，计算 mAP（mean Average Precision，综合"框得准不准 + 类别对不对"的指标）

训练日志里每行就是第 n 轮的三项 loss 和验证 mAP。**loss 总体下降、mAP 上升 = 训练正常**。

### 3.3 关键参数

| 参数 | 默认值 | 含义 | 调整建议 |
|---|---|---|---|
| `--epochs` | 30 | 训练轮数 | 数据少时 50–100 也常见；出现明显过拟合就减 |
| `--imgsz` | 640 | 输入分辨率 | 小目标多就加大（如 960），但显存和耗时上升 |
| `--batch` | 16 | 每步送几张图 | 显存不足（OOM）就减到 8/4 |
| `--model` | yolov8n.pt | 预训练权重 | 换 `yolov8s.pt` 提升精度 |
| `--device` | 0 | 0 = 第一块 GPU，`cpu` = 纯 CPU | 没有 GPU 时用 `cpu`（会慢 10 倍以上） |
| `--workers` | 8 | 数据加载进程数 | 默认即可，CPU 核多可加到 16 |

### 3.4 训练产出的文件怎么读

| 文件 | 用途 |
|---|---|
| `weights/best.pt` | 验证集最优权重，**部署用这个** |
| `weights/last.pt` | 最后一轮权重，断点续训用 |
| `results.csv` | 每轮的 loss / mAP 数值，可自己画图分析 |
| `results.png` | 上面的曲线图，一眼看趋势 |
| `confusion_matrix.png` | 混淆矩阵：哪类容易被认错 |
| `val_batch0_pred.jpg` | 验证集预测可视化，抽查效果 |

### 3.5 关于本 demo 的精度

合成数据图案较简单，`mAP50 = 1.0` / `mAP50-95 = 0.916` 只说明**训练、验证、部署管线是通的**，不代表真实飞行场景的精度。换成真实数据后这个数字通常会明显下降。

## 4. 训练好的模型怎么用

### 4.1 命令行：图片 / 文件夹 / 视频 / 摄像头 / 视频流

```bash
# 单张图片
yolo predict model=runs/train/evtol_yolov8n/weights/best.pt source=test.jpg

# 整个文件夹
yolo predict model=runs/train/evtol_yolov8n/weights/best.pt source=datasets/evtol_obstacle/images/val

# 视频文件
yolo predict model=runs/train/evtol_yolov8n/weights/best.pt source=video.mp4

# 本机摄像头（0 号设备）
yolo predict model=runs/train/evtol_yolov8n/weights/best.pt source=0

# 网络视频流（RTSP / HTTP）
yolo predict model=runs/train/evtol_yolov8n/weights/best.pt source=rtsp://192.168.1.10:554/stream
```

结果默认保存到 `runs/detect/predict/`。项目自带的 `predict.py` 是同一功能的封装，额外支持 `--conf` 阈值等参数：`python predict.py --source video.mp4 --conf 0.4`。

### 4.2 Python 代码集成（取检测结果做业务逻辑）

Ultralytics 会自动完成读图、缩放、归一化、NMS 后处理，返回结构化结果：

```python
from ultralytics import YOLO

model = YOLO("runs/train/evtol_yolov8n/weights/best.pt")

# 单张图片
r = model("test.jpg", conf=0.5)[0]
for cls, conf, xyxy in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist()):
    print(model.names[int(cls)], f"{conf:.2f}", [round(v) for v in xyxy])  # 类别、置信度、像素框
r.save("out.jpg")  # 保存带框的可视化图

# 视频 / 摄像头：stream=True 逐帧返回，不占内存
for r in model.predict(source="video.mp4", stream=True, conf=0.4, device=0):
    is_person = (r.boxes.cls == 0) & (r.boxes.conf > 0.6)   # 0 = person
    if is_person.any():
        print("检测到人员闯入，帧来源:", r.path)
        # 在这里接告警、避障策略、上报等业务逻辑
```

拿到 `boxes` 后可以自由做二次判断，比如"障碍物是否落在着陆区安全半径内"；只需要框的中心坐标和图像尺寸做换算。

### 4.3 部署格式怎么选

| 格式 | 适用场景 | 加载方式 |
|---|---|---|
| `.pt` | 开发调试、有 PyTorch 的环境 | `YOLO("best.pt")` |
| `.onnx` | 跨平台部署（Windows/Linux/ARM，CPU 或 GPU），Linux 机载计算机首选 | `YOLO("best_b1.onnx")` |
| `.engine` | NVIDIA GPU 上的最低延迟（本机实测约 1 ms/帧） | `YOLO("best_b1_fp16.engine")` |

三种格式的调用代码完全一样，Ultralytics 会自动识别并做对应后处理：

```python
from ultralytics import YOLO

m = YOLO("runs/export/best_b1.onnx")        # 或 best_b1_fp16.engine
r = m("test.jpg")[0]
print([r.names[int(c)] for c in r.boxes.cls.tolist()])  # ['vehicle', 'barrier', ...]
```

注意事项：

- ONNX / engine 都是**静态输入**（导出时固定 batch=1、640×640），换 batch 或分辨率要重新导出。
- `.engine` 与 GPU 架构和驱动绑定，换机器（包括 Jetson）必须在目标机上重新构建；`.onnx` 可以直接拷走用。
- 我们的导出脚本已把类别名（`person/vehicle/barrier`）写进 engine 元数据，加载后直接显示正确类别。

### 4.4 换成自己的数据

1. 按上面的目录结构准备 `images/train`、`labels/train`、`images/val`、`labels/val`；
2. 复制 `data.yaml`，改 `path` 和 `names`；
3. 训练时换数据配置即可：

```bash
python train.py --data datasets/mine/data.yaml --model yolov8s.pt --epochs 100
```

## 5. 本机实测结果

### 训练指标

YOLOv8n，30 epochs，RTX 4060 Laptop：

| 指标 | 数值 |
|---|---|
| 训练耗时 | 43 秒 |
| 显存峰值 | 2.54 GB |
| Precision / Recall | 0.996 / 1.000 |
| mAP50 / mAP50-95 | 1.000 / 0.916 |

各类 mAP50-95：person 0.843，vehicle 0.961，barrier 0.943。

### 推理延迟

batch=1、640×640，含数据传输与 GPU 同步，预热 20 次、计时 100 次（RTX 4060 Laptop）：

| 运行时 | 精度 | 平均 (ms) | P50 (ms) | P95 (ms) | FPS |
|---|---|---:|---:|---:|---:|
| TensorRT | FP16 | **1.10** | 0.97 | 1.56 | **911** |
| PyTorch | FP16 | 2.24 | 2.21 | 2.55 | 447 |
| ONNX Runtime (CUDA) | FP32 | 2.84 | 2.76 | 3.24 | 352 |
| PyTorch | FP32 | 3.07 | 3.07 | 3.80 | 326 |
| ONNX Runtime (CPU) | FP32 | 19.51 | 19.48 | 19.82 | 51 |

TensorRT FP16 相比 PyTorch FP32 提速约 2.8 倍。数字会随后台负载有 ±10% 波动，重新跑 `scripts/export_edge.py` 可复测。

## 6. 常见问题（FAQ）

**Q：训练报显存不足（CUDA out of memory）？**
降低 `--batch`（16 → 8 → 4）或 `--imgsz`（640 → 512）。YOLOv8n 在 8 GB 显卡上 batch 16 / 640px 峰值仅 2.5 GB，一般不会触发；同时跑其他 GPU 程序时才需要注意。

**Q：没有 NVIDIA 显卡能用吗？**
能，`python train.py --device cpu`，但训练和推理都会慢一个数量级。ONNX Runtime CPU 也可以推理（约 20 ms/帧）。

**Q：TensorRT engine 能拷到别的机器用吗？**
不能直接用。engine 与 GPU 架构/驱动版本绑定，换机器或换 Jetson 需要在目标机上重新构建；ONNX 没有这个限制。

**Q：远程服务器上摄像头打不开？**
`source=0` 需要本地图形/视频设备。远程环境请改用视频文件、RTSP 流，或把摄像头数据推流过来。

**Q：想提高真实场景精度？**
优先换更大模型（`yolov8s/m`）、提高输入分辨率（`--imgsz 960`）、补充真实数据与困难样本。模型大小、延迟、精度三者的权衡可用 `scripts/export_edge.py` 量化对比。

## 7. 目录结构

```txt
evtol-obstacle-detector/
├── README.md
├── train.py                  # 训练入口
├── predict.py                # 推理并保存标注图
├── scripts/
│   ├── make_dataset.py       # 合成 eVTOL 着陆区障碍物数据集
│   └── export_edge.py        # ONNX / TensorRT 导出 + 延迟基准
├── datasets/evtol_obstacle/  # YOLO 格式数据集（240 训练 / 60 验证）
├── runs/
│   ├── train/evtol_yolov8n/  # 权重、曲线、指标
│   ├── predict/val/          # 推理标注图
│   └── export/               # ONNX、engine、benchmark.json
└── .venv/                    # Python 3.12 环境
```

## 8. 已知限制

- 仅验证合成数据，类别与真实 eVTOL 感知需求（电线、鸟群、其他航空器等）不同。
- 未包含 INT8 量化、剪枝与蒸馏；TensorRT INT8 需要校准集，可作为下一步。
- 延迟数据仅代表 RTX 4060 Laptop，Jetson Orin Nano 等机载平台的实测延迟需在目标机上另测。

## 9. 参考资料

- [Ultralytics 文档](https://yolo-docs.readthedocs.io/)
- [Ultralytics GitHub](https://github.com/ultralytics/ultralytics)
- [TensorRT 文档](https://docs.nvidia.com/tensorrt/)
- [ONNX Runtime 文档](https://onnxruntime.ai/docs/)
