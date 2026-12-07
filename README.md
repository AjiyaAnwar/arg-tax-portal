# ARG Tax — Pakistan Tax & Corporate Law AI Assistant

Full-stack repository for the **ARG Tax & Corporate Law AI Assistant**, combining an Agentic RAG FastAPI backend (`backend/`) and a React 19 / TypeScript / Vite frontend (`frontend/`).

---

## Repository Structure

```text
arg-tax-main/
├── backend/                  # FastAPI + LangGraph Agentic RAG Backend
│   ├── app.py                # FastAPI entrypoint (Uvicorn)
│   ├── data/input_documents/ # Pakistan Tax, Corporate, Securities & Compliance Statutes (.md)
│   ├── scripts/              # Document ingestion (embed_folder.py, celery_worker.py) & CLI tests
│   ├── src/nvidia_rag/       # RAG server, api_v2.py (/api/v2/query), LangGraph ReAct agent & nodes
│   ├── tests/                # Pytest unit & integration suite
│   └── docker-compose.yml    # Qdrant, PostgreSQL, Redis, and RAG Backend containers
└── frontend/                 # React 19 + TypeScript + Vite Frontend
    ├── src/                  # Chat workspace, Login, ragClient.ts, styling
    ├── public/               # ARG branding SVGs & icons
    └── dist/                 # Production build output (via npm run build)
```

---

## Prerequisites

- **Python**: `3.11` (recommended; `>=3.11,<3.14` per `backend/pyproject.toml`)
- **Node.js & npm**: Node `20+` / npm `10+`
- **Docker Desktop** (for Qdrant, PostgreSQL, and Redis containers)
- **Valid API Keys**:
  - `LLM_API_KEY` (OpenAI or NVIDIA NIM compatible)
  - `EMBEDDING_API_KEY` & reachable `EMBEDDING_BASE_URL` (OpenAI `text-embedding-3-small`/`large` or NVIDIA NIM / local OpenAI-compatible server)
  - Optional web search fallback keys (`SERPAPI_API_KEY`, `GOOGLE_SEARCH_API_KEY` + `GOOGLE_CSE_ID`, or `TAVILY_API_KEY`)

---

## 1. Environment Configuration

### Backend (`backend/.env`)
Copy `backend/.env.example` to `backend/.env` and configure credentials (never commit `.env`):
- `QDRANT_HOST`, `QDRANT_PORT` (default `6335`), `QDRANT_COLLECTION_NAME` (`rag_knowledge_base`), `QDRANT_API_KEY`
- `POSTGRES_HOST`, `POSTGRES_PORT` (`5432` default, or `5434` if `5432`/`5433` are occupied locally), `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD`
- `REDIS_URL` (default `redis://localhost:6379/0`)
- `BACKEND_HOST` (`0.0.0.0`), `BACKEND_PORT` (`8000` default, or `8002` if `8000`/`8001` are in use)
- `LLM_MODEL_NAME`, `LLM_API_KEY`, `LLM_BASE_URL`
- `EMBEDDING_MODEL_NAME`, `EMBEDDING_API_KEY`, `EMBEDDING_BASE_URL`, `EMBEDDING_DIMENSION`

> Avoid inline `#` comments on the same line as `.env` numeric values (e.g., place `#` comments on their own line).

### Frontend (`frontend/.env`)
Copy `frontend/.env.example` to `frontend/.env` and set the backend URL:
```env
VITE_BACKEND_API_URL=http://localhost:8002
```

---

## 2. Infrastructure Startup (Qdrant, PostgreSQL, Redis)

```bash
cd backend
docker compose up -d qdrant postgres redis
```

Services started:
- **Qdrant**: `http://localhost:6335` (REST) / `6336` (gRPC)
- **PostgreSQL 16**: `localhost:${POSTGRES_PORT:-5432}` (`rag_audit_db`)
- **Redis 7**: `localhost:${REDIS_PORT:-6379}`

---

## 3. Backend Setup & Document Ingestion

### Create Python Virtual Environment & Install Dependencies
```bash
cd backend
py -3.11 -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# macOS/Linux:
# source .venv/bin/activate && pip install -r requirements.txt
```

### Ingest Knowledge Base Documents (`backend/data/input_documents/`)
```bash
cd backend
# Check current Qdrant collection & ingestion status:
.\.venv\Scripts\python.exe scripts\embed_folder.py --status

# Ingest all statutes (skips unchanged files via SHA-256 hash):
.\.venv\Scripts\python.exe scripts\embed_folder.py --folder data/input_documents

# Ingest or force re-ingest a single updated document:
.\.venv\Scripts\python.exe scripts\embed_folder.py --file "data/input_documents/The-Company-Act-2017-updated-18.8.2022.md" --force
```

### Optional: Start Celery Worker for Distributed Embedding
```bash
cd backend/scripts
..\.venv\Scripts\python.exe -m celery -A celery_worker worker --loglevel=info --pool=solo
```

### Start the Backend Server
```bash
cd backend
.\.venv\Scripts\python.exe app.py
```
- Backend base URL: `http://localhost:${BACKEND_PORT:-8000}`
- Health check: `GET http://localhost:${BACKEND_PORT:-8000}/api/v2/health`
- Interactive Swagger API Docs: `http://localhost:${BACKEND_PORT:-8000}/api/docs`

---

## 4. Frontend Setup & Startup

```bash
cd frontend
npm install
npm run dev
```
For production build & preview:
```bash
cd frontend
npm run lint
npm run build
npm run preview -- --port 4173
```

---

## 5. Testing Commands

### Backend Automated Tests
```bash
backend\.venv\Scripts\python.exe -m pytest backend\tests -v
```

### Live CLI RAG Query Test
```bash
backend\.venv\Scripts\python.exe backend\scripts\test_rag.py --url http://localhost:8002 --query "Explain the applicability of Section 111 of the Income Tax Ordinance, 2001."
```

### Frontend Lint & Build
```bash
cd frontend
npm run lint
npm run build
```

---

## 6. Vercel + ngrok Deployment

### Frontend on Vercel
1. Import the GitHub repository in Vercel and set **Root Directory** to `frontend`.
2. Framework Preset: **Vite** (configured automatically via `frontend/vercel.json`).
3. Set Environment Variable in Vercel:
   - `VITE_BACKEND_API_URL=https://<your-ngrok-domain>` (no trailing slash).
4. Deploy. (`ragClient.ts` automatically sends `ngrok-skip-browser-warning: true` on all API/health requests; you can also override the backend URL anytime in the sidebar ⚙️ modal.)

### Backend via Docker + ngrok
1. Start the full backend stack in Docker:
   ```bash
   cd backend
   docker compose up -d --build
   ```
2. Expose the backend port (`8002` or `8000`) with ngrok:
   ```bash
   ngrok http 8002
   ```
3. Copy the `https://....ngrok-free.app` (or custom ngrok) URL into Vercel's `VITE_BACKEND_API_URL` or the frontend's ⚙️ Backend Settings modal.

---

## 7. Troubleshooting

- **Port conflicts (`5432` or `8000`/`8001` already in use)**: Set `POSTGRES_PORT=5434` and `BACKEND_PORT=8002` in `backend/.env` and `VITE_BACKEND_API_URL=http://localhost:8002` in `frontend/.env`.
- **Qdrant `Can not create shard holder` on `v1.11.0`**: Use `qdrant/qdrant:latest` (already configured in `backend/docker-compose.yml`) if the existing `qdrant_storage` volume contains newer shard metadata.
- **PostgreSQL `password authentication failed` on existing volume**: Docker Postgres only applies `POSTGRES_PASSWORD` on first volume initialization; sync `rag_admin` password in the running container or recreate a fresh volume if no audit data needs to be kept.
- **Embedding/LLM `401` or connection refused**: Verify `LLM_API_KEY` and `EMBEDDING_BASE_URL` in `backend/.env` point to active endpoints with valid credentials.
