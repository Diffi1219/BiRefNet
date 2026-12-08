# Windows 上用 BiRefNet 分割遥感光伏板

## 1. 环境

使用 Anaconda Prompt。已有 `brfnet` 时直接激活。首次创建时执行下面的第一条命令，然后激活。

```bat
conda create -n brfnet python=3.10 -y
conda activate brfnet
cd /d C:\ZZworkspace\zyworkspace\project\codes\dis\BiRefNet
```

首次安装依赖时执行。当前 Windows 显卡环境使用 CUDA 12.6 版 PyTorch。

```bat
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

## 2. 训练与续训

首次训练和中断后续训使用同一条命令。默认 `resume='auto'`，从最近一个已完成验证并保存的 epoch 接着训练。

```bat
python train.py configs/birefnet_r50_solar_general.py
```

续训会恢复优化器、学习率调度器、全局更新步，以及新版检查点里的随机状态。要延长训练，调大 `epochs` 后重跑命令。要开始独立实验，复制配置并换文件名。要从指定轮次另开实验，在新配置的 `resume` 填检查点路径。

## 3. 测试

有训练权重后执行。`test_checkpoint='best'` 使用验证集 IoU 最高的权重。可改成 `'latest'` 或指定 `.pth` 路径。

```bat
python test.py configs/birefnet_r50_solar_general.py
```

## 4. 看日志与四联图

训练或测试生成日志后，在另一个已激活 `brfnet` 的终端执行。浏览器打开 `http://localhost:6006`。

```bat
tensorboard --logdir work_dir/birefnet_r50_solar_general
```

| 目录 | 内容 |
| --- | --- |
| `train/updates/` | Scalars 的 `train/loss`、`train/lr`、`train/lr_backbone`，每 50 个全局更新步记录一次 |
| `train/validation/` | Scalars 的 `train/epoch_loss` 和 `val/*`。Images 的四个固定样本用 epoch 切换，两者的 step 都是 epoch |
| `train/` | `train.log`、最近三个 `epoch_*.pth` 和一个 `best_epoch_*.pth` |
| `test/<时间戳>/` | `test.log`、TensorBoard 事件文件，以及 `vis/` 中全部测试图片的二值预测掩码。 |
| `test/<时间戳>/vis/` | 每个测试样本一个单波段 `.tif`，沿用原标签文件的主名，前景为 255、背景为 0。预测掩码对齐 `test/image/` 中对应原始影像的像素网格，并保留其 GeoTIFF 坐标系和地理变换。 |

表中的目录均位于 `work_dir/<配置文件名>/` 下。`val/*` 和 `test/*` 都包含像素 Accuracy、前景 Precision、Recall、F1 和 IoU。TensorBoard 的测试 Images 保存按文件名排序的前 `test_visual_count=20` 张四联图，其中 Overlay 仅在预测区域叠加淡绿色；全部测试预测掩码保存在 `test/<时间戳>/vis/`。

## 5. 改训练配置

编辑 `configs/birefnet_r50_solar_general.py`。

| 要改什么 | 参数 |
| --- | --- |
| 数据目录、划分和输出根目录 | `dataset_root`、`training_set`、`validation_set`、`testsets`、`work_dir` |
| 总轮数、续训来源、测试权重 | `epochs`、`resume`、`test_checkpoint` |
| 显卡、精度、批量、加载进程、随机种子 | `device`、`mixed_precision`、`batch_size`、`batch_size_valid`、`num_workers`、`rand_seed` |
| 输入尺寸和训练增强 | `size`（宽、高均为 32 的倍数）、`preproc_methods` |
| 优化器、学习率、衰减和损失 | `optimizer`、`lr`、`backbone_lr_multiplier`、`lr_scheduler`、`min_lr_ratio`、`weight_decay`、`lambdas_pix_last` |
| 骨干预训练和是否参与更新 | `backbone_checkpoint`、`freeze_bb` |
| 记录间隔、保留数、验证和测试预览图数、预测阈值 | `log_interval`、`keep_recent`、`visual_count`、`test_visual_count`、`threshold` |

快速小测可在独立配置里用 `sample_indices` 选择 `train`、`val`、`test` 的样本索引。索引从 0 开始，基于每个划分按文件名的排序。程序直接读取原数据。正式运行保留 `sample_indices={}`。

正式训练的 `rand_seed=42`。每次启动初始化随机数生成器，训练中的洗牌和随机增强沿同一随机序列运行。

`mixed_precision` 可选 `'bf16'`、`'fp16'` 或 `'no'`。正式配置按轮执行余弦下降，`min_lr_ratio` 为各参数组最低学习率与其初始学习率的比值。续训沿用检查点内的优化器参数和学习率计划。延长余弦训练时，达到原计划最低值后保持该值。改学习率计划或模型结构时，使用新配置名开启实验。配置里的相对路径以 BiRefNet 根目录为基准。
