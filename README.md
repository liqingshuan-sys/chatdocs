# 📄 chatdocs — AI 文档问答系统

上传文档，基于 RAG（检索增强生成）技术进行智能问答。支持多种文件格式，提供流式回答。

## 架构

```
用户 → [Next.js 前端] → [FastAPI 后端] → [RAG Engine]
                            ↓               ├── Embedding (sentence-transformers / OpenAI)
                            ↓               ├── Vector Store (内存 / pgvector)
                            ↓               └── LLM (本地模拟 / OpenAI)
```

## 技术栈

| 层       | 技术                          |
|----------|-------------------------------|
| 前端     | Next.js 15 + React 19 + Tailwind CSS |
| 后端     | Python FastAPI + Uvicorn      |
| RAG      | LangChain 文本分割 + sentence-transformers / OpenAI |
| 向量存储 | 内存（开发）+ pgvector（生产） |
| 容器化   | Docker Compose                |

## 快速开始

### 方式一：本地运行（开发模式）

**后端：**

```bash
cd backend
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python main.py
# → http://localhost:8000
```

**前端：**

```bash
cd frontend
npm install
npm run dev
# → http://localhost:3000
```

### 方式二：Docker Compose

```bash
docker compose up -d
# 前端 :3000  |  后端 :8000
```

## API

| 方法     | 端点                      | 说明             |
|----------|---------------------------|------------------|
| `POST`   | `/api/documents/upload`   | 上传文档         |
| `GET`    | `/api/documents`          | 文档列表         |
| `DELETE` | `/api/documents/{id}`     | 删除文档         |
| `POST`   | `/api/chat`               | 流式问答（SSE）  |
| `GET`    | `/api/health`             | 健康检查         |

### 使用示例

```bash
# 上传文档
curl -X POST -F "file=@report.txt" http://localhost:8000/api/documents/upload

# 提问
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "文档的主要内容是什么？"}'
```

## 配置

环境变量见 `.env.example`：

- `USE_LOCAL_EMBEDDING=true` — 使用本地模型（无需 API Key）
- `USE_LOCAL_EMBEDDING=false` — 使用 OpenAI（需设置 `OPENAI_API_KEY`）
- `CHUNK_SIZE` / `CHUNK_OVERLAP` / `TOP_K` — RAG 参数调优
