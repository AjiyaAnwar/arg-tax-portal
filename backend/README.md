# Pakistan Tax & Corporate Law Agentic ReAct RAG Engine

A high-performance, multi-stage **Agentic Retrieval-Augmented Generation (RAG)** backend purpose-built for Pakistan Federal and Provincial Tax Law research, legal compliance, and corporate tax advisory.

The engine provides authoritative, verifiable legal analyses grounded in the latest statutory texts:
- **Income Tax Ordinance, 2001** (amended up to 2026)
- **Sales Tax Act, 1990** & **Sales Tax Rules, 2006**
- **Federal Excise Act, 2005**
- **Customs Act, 1969**
- **Provincial Sales Tax on Services Acts** (Sindh, Punjab, KP, Balochistan, ICT)
- **FBR SROs, General Orders, and Circulars**

---

## Key Capabilities & Architectural Highlights

```mermaid
flowchart TD
    User["Client / Frontend UI"] -->|POST /api/v2/query| API["FastAPI Gateway"]
    API --> S0["Stage 0: Security Shield & Sanitization"]
    S0 --> S1["Stage 1: Google Search Hinting & Query Expander"]
    S1 --> S2["Stage 2: Hybrid Qdrant Retrieval (Dense + Sparse BM25)"]
    S2 --> S3["Stage 3: Cross-Encoder BAAI Reranker & Score Calibration"]
    S3 --> S4["Stage 4: Token Budgeting & Chunk Selection (Top-10)"]
    S4 --> S5["Stage 5: LangGraph ReAct Legal Reasoning & Active Web Search"]
    S5 --> S6["Stage 6: Output Sanitization & PostgreSQL Audit Logger"]
    S6 --> Response["Unified JSON Response with CoT Reasoning & Citations"]
```

### 1. Live Web Search-Assisted Query Expansion & Statutory Pinpointing
- Integrates Google Search (via SerpAPI / Google CSE / Tavily) to extract real-time statutory hints before query expansion.
- Automatically pinpoints the exact **Governing Ordinance/Act** and **Section/Rule citations** (e.g. `Section 39(1)(la)`, `Section 39(3)`, `Section 85(5)`, `Rule 40 of Chapter VI`) and injects them into vector and sparse candidate searches.

### 2. Multi-Stage Hybrid Retrieval & Calibrated Reranking
- **Dense Vector Search**: High-dimensional embeddings queried against Qdrant vector database.
- **Sparse Keyword Search**: BM25 sparse index candidate generation for exact section and rule numbers.
- **Candidate Fusion & MLX Reranker**: Cross-encoder reranking powered by `BAAI-bge-reranker-v2-m3` with non-linear calibration to intuitive confidence percentage scores (0.0 to 1.0).

### 3. Dynamic Query Classification & Adaptive Conciseness
- **Category A (Simple / Definitional / Rule Queries)**: Delivers concise, focused, direct answers (1 to 3 compact paragraphs) citing the exact Section and governing Statute up front without boilerplate.
- **Category B (Complex / Comparative / Scenario Queries)**: Generates a comprehensive multi-layered breakdown covering Executive Summary, Statutory Framework, Bilateral Analysis (Donee/Donor or Buyer/Seller), Interplay & Evidentiary Scrutiny (Section 111/116), and Practical Compliance Checklists.
- **Category C (Greetings & Pleasantries)**: Courteous 2-sentence introduction outlining statutory domains.

### 4. Native Multi-Turn Chat Template & Conversation State
- Full OpenAI-compatible chat history support (`messages: [{"role": "user"|"assistant", "content": "..."}]`).
- Automatically resolves follow-up queries within prior conversational context while preserving chat memory across turns.

### 5. Transparent Chain-of-Thought (CoT) Reasoning & Citations
- Extracts LLM reasoning traces into a separate `reasoning_content` field for collapsible frontend UI display.
- Every legal claim is strictly anchored to its governing statutory sections and rules.

---

## API Reference

### Unified Query Endpoint
`POST /api/v2/query`

#### Request Payload
Accepts either a single query or a multi-turn conversation array:

```json
{
  "messages": [
    {
      "role": "user",
      "content": "What are the tax implications of gifting cash vs real estate to a spouse under Pakistan tax law?"
    }
  ],
  "user_id": "client_session_123"
}
```

*Or single query format:*
```json
{
  "query": "Who is considered a relative under Section 85(5) of the Income Tax Ordinance?",
  "user_id": "client_session_123"
}
```

#### Response Structure

```json
{
  "query_id": "query_e737f7a5c67f",
  "original_query": "What are the tax implications of gifting cash vs real estate to a spouse under Pakistan tax law?",
  "sanitized_query": "What are the tax implications of gifting cash vs real estate to a spouse under Pakistan tax law?",
  "expanded_keywords": [
    "Income Tax Ordinance, 2001",
    "Section 39(1)(la)",
    "Section 39(3)",
    "Section 85(5)",
    "Section 79",
    "Section 111"
  ],
  "retrieved_chunk_count": 10,
  "filtered_chunk_count": 10,
  "final_chunk_count": 10,
  "retrieved_chunks": [
    {
      "content": "...",
      "score": 0.8842,
      "metadata": {
        "title": "Practical Handbook of Income Tax",
        "page": 1035
      }
    }
  ],
  "web_search_used": true,
  "final_response": "## Executive Summary\n...",
  "reasoning_content": "Chain-of-Thought Statutory Analysis:\n...",
  "security_warnings": [],
  "total_execution_time_ms": 3420.5,
  "token_usage": {
    "query_expansion_tokens": { "total_tokens": 142 },
    "retrieval_stage_tokens": { "total_retrieval_tokens": 380 },
    "agent_generation_tokens": { "total_tokens": 1150 },
    "total_query_tokens": 1672
  },
  "workflow_trace": [
    { "step_name": "0_security_sanitization", "execution_time_ms": 1.2, "details": {} },
    { "step_name": "1_query_expansion", "execution_time_ms": 612.4, "details": {} },
    { "step_name": "2_retrieval_and_reranking", "execution_time_ms": 845.0, "details": {} },
    { "step_name": "3_react_reasoning_and_response", "execution_time_ms": 1961.9, "details": {} }
  ]
}
```

---

## Project Structure

```text
rag/
├── app.py                                   # FastAPI entrypoint launcher (uvicorn)
├── pyproject.toml                           # Python package configuration & dependencies
├── scripts/
│   ├── batch_ingestion.py                  # Knowledge base document indexing script
│   ├── embed_folder.py                     # Document embedding & vectorization utility
│   └── test_rag.py                         # End-to-end RAG testing & evaluation suite
├── src/
│   └── nvidia_rag/
│       ├── ingestor_server/                 # Document parsing & vector store ingestion
│       ├── rag_server/
│       │   ├── server.py                   # Main FastAPI server & route handlers
│       │   ├── api_v2.py                   # Unified /api/v2/query router & audit logger
│       │   ├── prompts_custom.yaml         # Customizable system prompts & instructions
│       │   ├── agentic_rag/
│       │   │   └── custom_react_agent.py   # LangGraph ReAct Agent with Web Search Loop
│       │   └── nodes/
│       │       ├── query_expander.py       # Google Search hints + LLM section expander
│       │       ├── retrieval_engine.py     # Qdrant Hybrid search + BGE reranking engine
│       │       └── prompt_loader.py        # System prompt configuration loader
│       └── utils/
│           ├── postgres_logger.py          # PostgreSQL async audit logging
│           ├── security.py                 # Security shield & prompt sanitizer
│           └── llm.py                      # Multi-provider LLM connector
└── README.md
```

---

## Getting Started

### 1. Prerequisites
- **Python**: 3.12+
- **Qdrant Vector Database**: Running on `localhost:6335` (or configured via `.env`)
- **PostgreSQL**: For audit trail logging on `localhost:5432`

### 2. Environment Configuration
Create a `.env` file in the root directory:

```env
# LLM Provider Configuration
LLM_MODEL_NAME=meta/llama-3.1-70b-instruct
LLM_API_KEY=your_llm_api_key_here
LLM_BASE_URL=https://integrate.api.nvidia.com/v1

# Search Engine API Keys
SERPAPI_API_KEY=your_serpapi_key_here
GOOGLE_SEARCH_API_KEY=your_google_search_key_here
GOOGLE_CSE_ID=your_google_cse_id_here

# Vector Database (Qdrant)
QDRANT_HOST=localhost
QDRANT_PORT=6335
QDRANT_COLLECTION_NAME=rag_knowledge_base

# PostgreSQL Audit Database
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_DB=rag_audit_db
POSTGRES_USER=rag_admin
POSTGRES_PASSWORD=your_postgres_password
```

### 3. Running the Server

```bash
# Start the API server
python app.py
```

The server will initialize on `http://0.0.0.0:8000`. Interactive OpenAPI documentation is available at `http://localhost:8000/docs`.

### 4. Running Verification Tests

```bash
python scripts/test_rag.py
```

---

## License
Proprietary & Confidential. All rights reserved.
