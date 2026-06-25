# PlateTrack

PlateTrack 是一个 Web 车牌识别、过车检索与历史回放系统。项目包含 FastAPI 后端、Vue 3 前端、SQLite 持久化，以及基于车牌检测权重和 CRNN+CTC OCR 权重的 Python 推理链路。

## 核心流程

1. 上传图片或视频。
2. 后端保存源文件，调用 AI 引擎完成车牌检测、裁剪、OCR、多帧融合和轨迹合并。
3. 视频任务通过 SSE 返回实时进度，同时生成原始预览帧、含框预览帧和含框回放视频。
4. 完成后的图片、视频、截图、过车记录和回放视频进入历史记录，可在页面中查看、检索或删除。

## Docker 快速启动

默认 Docker 复现使用 CPU 推理，历史数据写入 Docker volume。Docker Desktop 和 OrbStack 都可以运行下面的命令。

推荐使用一键脚本启动。脚本默认叠加 `docker-compose.mirror.yml`，适合 Docker Hub 访问不稳定的网络环境：

```bash
./scripts/docker_up.sh
```

后台启动：

```bash
./scripts/docker_up.sh -d
```

如果确认本机可以直接访问 Docker Hub，也可以关闭镜像源覆盖：

```bash
PLATETRACK_USE_MIRROR=0 ./scripts/docker_up.sh
```

也可以直接使用 Docker Compose：

```bash
docker compose up --build
```

如果在国内网络或 OrbStack 环境下拉取 Docker Hub 基础镜像超时，使用镜像源覆盖文件：

```bash
docker compose -f docker-compose.yml -f docker-compose.mirror.yml up --build
```

也可以手动指定基础镜像：

```bash
PLATETRACK_NODE_IMAGE=docker.m.daocloud.io/library/node:22-bookworm-slim \
PLATETRACK_PYTHON_IMAGE=docker.m.daocloud.io/library/python:3.11-slim \
docker compose up --build
```

打开：

```text
http://localhost:8000
```

健康检查：

```bash
curl http://localhost:8000/api/health
```

停止服务：

```bash
docker compose down
```

如需同时删除 Docker 中保存的历史任务、上传文件、截图和回放视频：

```bash
docker compose down -v
```

## 本地开发

后端：

```bash
conda activate dl
python -m pip install -r requirements.txt
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

前端：

```bash
cd frontend
npm install
npm run dev
```

打开：

```text
http://127.0.0.1:5173
```

## 数据与模型资产

仓库保留最小复现所需资产：

- `models/detector/plate_detector.pt`：车牌检测权重。
- `models/recognizer/current.pt`：CRNN+CTC 车牌识别权重。
- `models/recognizer/char_vocab.json`：识别字符表。
- `datasets/cblprd_manifests/`：完整 CBLPRD 清单、字符表和检查报告。
- `datasets/cblprd_sample.zip`：小型样例数据包，用于 smoke 测试。
- `datasets/cblprd_sample_manifests/`：样例数据清单。

完整 `CBLPRD-330k_v1.zip` 和解压后的 `CBLPRD-330k_v1/` 不进入 Git。需要完整训练时，将原始压缩包放在项目根目录，路径保持为：

```text
CBLPRD-330k_v1.zip
```

训练清单中的 `zip_path` 默认引用该文件名。

## 历史数据保存位置

本地开发默认写入：

```text
storage/
├── uploads/            # 上传的源图片、源视频
├── snapshots/          # 最佳车牌截图
├── previews/           # 实时原始/含框预览帧
├── annotated_videos/   # 含框回放视频
├── db/                 # SQLite 数据库
└── cache/              # Ultralytics / Matplotlib 缓存
```

Docker 运行时写入 `/data/storage`，由 `platetrack-storage` volume 持久化。`storage/` 是运行产物目录，不作为源码上传。

## 常用命令

后端测试：

```bash
conda run -n dl python -m unittest discover
```

前端构建：

```bash
cd frontend
npm run build
```

样例数据 smoke 训练：

```bash
conda run -n dl python training/train_recognizer.py \
  --config training/configs/cblprd_sample.yaml \
  --max-train-batches 1
```

完整 CBLPRD 清单重新生成：

```bash
conda run -n dl python scripts/convert_cblprd.py \
  --zip CBLPRD-330k_v1.zip \
  --output-dir datasets/cblprd_manifests
```

## 当前限制

- Docker 默认 CPU 推理，适合复现和演示；长视频和大批量训练建议使用 GPU 环境。
- CBLPRD 是车牌裁剪图数据，适合 OCR 训练和验证，不直接代表道路场景检测性能。
- 完整数据集体积较大，仓库只提供清单和小样例数据包；完整训练需自行放置原始压缩包。
