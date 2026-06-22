# 远端训练流程

## 准备清单

在任意能访问原始压缩包的机器上运行：

```bash
python scripts/convert_cblprd.py \
  --zip /path/to/CBLPRD-330k_v1.zip \
  --output-dir datasets/cblprd_manifests
```

该命令会生成：

- `train.jsonl`
- `val.jsonl`
- `char_vocab.json`
- `dataset_report.json`

清单行会记录压缩包路径和包内图片路径，因此训练代码不依赖项目的本机绝对路径。

## 训练

如果远端路径不同，先修改 `training/configs/cblprd_recognizer.yaml`，然后运行：

```bash
python training/train_recognizer.py \
  --config training/configs/cblprd_recognizer.yaml \
  --device cuda:0
```

断点续训：

```bash
python training/train_recognizer.py \
  --config training/configs/cblprd_recognizer.yaml \
  --resume training/outputs/cblprd_recognizer/last_checkpoint.pt \
  --device cuda:0
```

输出文件：

- `training_log.csv`
- `last_checkpoint.pt`
- `best_recognizer.pt`

## 验证、推理与导出

```bash
python training/val_recognizer.py \
  --config training/configs/cblprd_recognizer.yaml \
  --weights training/outputs/cblprd_recognizer/best_recognizer.pt \
  --device cuda:0

python training/infer_recognizer.py \
  --weights training/outputs/cblprd_recognizer/best_recognizer.pt \
  --image /path/to/cropped_plate.jpg

python training/export_model.py \
  --weights training/outputs/cblprd_recognizer/best_recognizer.pt \
  --output training/outputs/recognizer.torchscript
```

## 权重回传

将远端验证通过的输出复制回本项目，例如：

```text
models/recognizer/current.pt
models/recognizer/char_vocab.json
```

随后更新 AI 引擎配置，让系统加载新的 CRNN+CTC 识别权重。默认 Web 复现流程会优先读取 `models/recognizer/current.pt`。
