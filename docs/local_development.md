# 本地开发

## 环境准备

```bash
conda activate dl
python -m pip install -r requirements.txt
```

后端运行时会把 Ultralytics 和 Matplotlib 缓存写入 `storage/cache/`，避免写入用户目录。

## 后端

```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

健康检查：

```bash
curl http://127.0.0.1:8000/api/health
```

## 前端

```bash
cd frontend
npm install
npm run dev
```

开发入口：

```text
http://127.0.0.1:5173
```

Vite 会把 `/api` 代理到 `http://127.0.0.1:8000`。

## 构建与测试

```bash
conda run -n dl python -m unittest discover
cd frontend
npm run build
```

构建后的 `frontend/dist/` 可由 FastAPI 同源托管；Docker 镜像使用的就是这一路径。

## 运行数据

本地开发历史数据保存在 `storage/`：

- `uploads/`：上传的源文件。
- `snapshots/`：车牌截图。
- `previews/`：实时预览帧。
- `annotated_videos/`：含框回放视频。
- `db/platetrack.sqlite`：任务、轨迹和观测记录。

这些目录是运行产物，不进入 Git。
