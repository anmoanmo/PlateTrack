# 数据与模型说明

## 仓库内资产

仓库保留能支持阅读、启动和 smoke 测试的最小资产：

- `models/detector/plate_detector.pt`
- `models/recognizer/current.pt`
- `models/recognizer/char_vocab.json`
- `datasets/cblprd_manifests/`
- `datasets/cblprd_sample.zip`
- `datasets/cblprd_sample_manifests/`

其中 `datasets/cblprd_sample.zip` 只包含少量裁剪车牌图，用于确认数据加载和训练脚本能跑通，不用于评估模型效果。

## 完整训练数据

完整 CBLPRD 数据不进入 Git。需要完整训练时，把原始压缩包放在项目根目录：

```text
CBLPRD-330k_v1.zip
```

当前完整清单位于 `datasets/cblprd_manifests/`，清单行会引用这个压缩包文件名。

如需重新生成清单：

```bash
conda run -n dl python scripts/convert_cblprd.py \
  --zip CBLPRD-330k_v1.zip \
  --output-dir datasets/cblprd_manifests
```

## 训练产物

`training/outputs/` 是本地训练输出目录，不进入 Git。需要保留某次训练结果时，应将最终权重复制到：

```text
models/recognizer/current.pt
models/recognizer/char_vocab.json
```

## 运行历史

`storage/` 保存上传文件、截图、预览帧、含框视频和 SQLite 数据库。它是运行期状态，不应上传到源码仓库。
