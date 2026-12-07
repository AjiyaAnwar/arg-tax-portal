import asyncio
import json
import logging
import math
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import httpx
from qdrant_client import QdrantClient, models

from nvidia_rag.utils.env_utils import get_env_bool, get_env_float, get_env_int, get_env_str

logger = logging.getLogger(__name__)


def build_embeddings_client(
    model_name: str,
    api_key: str,
    base_url: str,
    dimensions: Optional[int] = None,
):
    """Create either NVIDIAEmbeddings or OpenAIEmbeddings depending on base_url."""
    is_nvidia = "nvidia" in (base_url or "").lower()
    if is_nvidia:
        from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings

        return NVIDIAEmbeddings(
            model=model_name,
            nvidia_api_key=api_key,
            base_url=base_url,
        )
    from langchain_openai import OpenAIEmbeddings

    kwargs: Dict[str, Any] = {
        "model": model_name,
        "api_key": api_key,
        "base_url": base_url if base_url else None,
    }
    if dimensions and dimensions > 0 and model_name.startswith("text-embedding-3"):
        kwargs["dimensions"] = dimensions
    return OpenAIEmbeddings(**kwargs)


class MultiStageRetrievalEngine:
    def __init__(self):
        self.qdrant_host = get_env_str("QDRANT_HOST", "localhost")
        self.qdrant_port = get_env_int("QDRANT_PORT", 6333)
        self.qdrant_grpc_port = get_env_int("QDRANT_GRPC_PORT", 6334)
        self.qdrant_prefer_grpc = get_env_bool("QDRANT_PREFER_GRPC", False)
        self.collection_name = get_env_str("QDRANT_COLLECTION_NAME", "rag_knowledge_base")
        self.qdrant_api_key = get_env_str("QDRANT_API_KEY", "")

        self.embedding_model = get_env_str("EMBEDDING_MODEL_NAME", "bge-m3-mlx-fp16")
        self.embedding_api_key = get_env_str("EMBEDDING_API_KEY", "")
        self.embedding_base_url = get_env_str(
            "EMBEDDING_BASE_URL", "https://integrate.api.nvidia.com/v1"
        )
        self.embedding_dimension = get_env_int("EMBEDDING_DIMENSION", 1024)

        self.hybrid_alpha = max(0.0, min(1.0, get_env_float("HYBRID_ALPHA", 0.5)))
        self.rrf_k = max(1, get_env_int("RRF_K", 60))

        self.primary_top_k = get_env_int("PRIMARY_RERANK_TOP_K", 50)
        self.final_top_k = get_env_int("FINAL_TOP_K", 10)

        self.primary_rerank_model = get_env_str(
            "PRIMARY_RERANK_MODEL_NAME", "BAAI-bge-reranker-v2-m3-mlx-fp16"
        )
        self.primary_rerank_api_key = get_env_str(
            "PRIMARY_RERANK_API_KEY", self.embedding_api_key
        )
        self.primary_rerank_base_url = get_env_str(
            "PRIMARY_RERANK_BASE_URL", self.embedding_base_url
        )

        self.secondary_rerank_model = get_env_str(
            "SECONDARY_RERANK_MODEL_NAME", self.primary_rerank_model
        )
        self.secondary_rerank_api_key = get_env_str(
            "SECONDARY_RERANK_API_KEY", self.primary_rerank_api_key
        )
        self.secondary_rerank_base_url = get_env_str(
            "SECONDARY_RERANK_BASE_URL", self.primary_rerank_base_url
        )

        self.relevancy_filter_model_name = get_env_str(
            "RELEVANCY_FILTER_MODEL_NAME", "gemma-4-E2B-it-MLX-4bit"
        )
        self.relevancy_filter_api_key = get_env_str(
            "RELEVANCY_FILTER_API_KEY", get_env_str("LLM_API_KEY", "")
        )
        self.relevancy_filter_base_url = get_env_str(
            "RELEVANCY_FILTER_BASE_URL", get_env_str("LLM_BASE_URL", "")
        )
        self.filter_threshold = get_env_float("RELEVANCY_MIN_SCORE_THRESHOLD", 0.5)

        self.llm_model_name = get_env_str("LLM_MODEL_NAME", "")
        self.llm_api_key = get_env_str("LLM_API_KEY", "")
        self.llm_base_url = get_env_str("LLM_BASE_URL", "")

        self.client: Optional[QdrantClient] = self._get_qdrant_client()

    def _get_qdrant_client(self) -> Optional[QdrantClient]:
        if getattr(self, "client", None) is not None:
            return self.client
        try:
            url = f"http://{self.qdrant_host}:{self.qdrant_port}"
            self.client = QdrantClient(
                url=url,
                grpc_port=self.qdrant_grpc_port,
                prefer_grpc=False,
                api_key=self.qdrant_api_key if self.qdrant_api_key else None,
                https=False,
                check_compatibility=False,
                timeout=15,
            )
            return self.client
        except Exception as e:
            logger.warning(f"Failed to initialize Qdrant Client: {e}")
            self.client = None
            return None

    def _calibrate_rerank_score(self, raw_score: float) -> float:
        """Calibrate raw reranker scores into a 0.0 - 1.0 confidence score."""
        if raw_score <= 0.0:
            return 0.0
        if raw_score >= 1.0:
            return 1.0
        scaled = math.log10(max(raw_score, 1e-6) * 1e4) / 4.0
        return round(max(0.0, min(1.0, scaled)), 4)

    def _compute_lexical_hybrid_score(
        self, chunk: Dict[str, Any], primary_query: str, keywords: List[str]
    ) -> float:
        """
        Compute a calibrated 0.0-1.0 relevance score combining dense cosine similarity,
        RRF fusion rank, and exact statutory keyword/section matches when an external
        /rerank HTTP endpoint is unavailable.
        """
        content_lower = (chunk.get("content") or "").lower()
        dense = max(0.0, min(1.0, float(chunk.get("dense_score", 0.0))))

        # Extract meaningful query/keyword terms (sections, numbers, legal nouns)
        terms: List[str] = []
        for kw in keywords:
            k = kw.strip().lower()
            if len(k) >= 2 and k not in terms:
                terms.append(k)
        for token in re.findall(r"[a-zA-Z0-9()/-]{3,}", primary_query.lower()):
            if token not in {
                "what",
                "when",
                "where",
                "which",
                "explain",
                "about",
                "under",
                "between",
                "pakistan",
                "relevant",
                "provisions",
                "framework",
                "concerning",
            } and token not in terms:
                terms.append(token)

        if terms:
            hits = sum(1 for t in terms if t in content_lower)
            lexical_ratio = min(1.0, hits / max(1, min(len(terms), 6)))
        else:
            lexical_ratio = 0.0

        rrf_bonus = min(0.15, float(chunk.get("rrf_score", 0.0)) * 3.0)
        combined = (0.65 * dense) + (0.30 * lexical_ratio) + rrf_bonus
        return round(max(0.0, min(1.0, combined)), 4)

    async def _call_rerank_endpoint(
        self,
        base_url: str,
        api_key: str,
        model: str,
        query: str,
        documents: List[str],
    ) -> Optional[List[Tuple[int, float]]]:
        """Call an external /rerank endpoint asynchronously if supported."""
        if not base_url or "api.openai.com" in base_url.lower():
            return None
        rr_url = f"{base_url.rstrip('/')}/rerank"
        payload = {"model": model, "query": query, "documents": documents}
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.post(rr_url, json=payload, headers=headers)
                if resp.status_code == 200:
                    results = resp.json().get("results", [])
                    return [
                        (int(r.get("index")), float(r.get("relevance_score", 0.0)))
                        for r in results
                        if r.get("index") is not None
                    ]
        except Exception as e:
            logger.debug(f"Rerank endpoint {rr_url} unavailable: {e}")
        return None

    async def _llm_batch_relevancy_filter(
        self,
        primary_query: str,
        candidates: List[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], str, int]:
        """
        Filter chunks using the configured relevancy filter endpoint if reachable,
        falling back to a single batched LLM JSON filter via the main LLM, or
        calibrated score thresholding if no LLM is reachable.
        """
        if not candidates:
            return [], "none", 0

        # Try dedicated per-chunk endpoint first only if it's NOT the main OpenAI URL
        # and looks reachable
        dedicated_url = (
            f"{self.relevancy_filter_base_url.rstrip('/')}/chat/completions"
            if self.relevancy_filter_base_url
            else ""
        )
        use_dedicated = bool(
            dedicated_url and "api.openai.com" not in dedicated_url.lower()
        )

        if use_dedicated:
            filter_headers = (
                {"Authorization": f"Bearer {self.relevancy_filter_api_key}"}
                if self.relevancy_filter_api_key
                else {}
            )
            try:
                async with httpx.AsyncClient(timeout=4.0) as probe_client:
                    # Quick probe on first chunk so we don't fire 20 failing requests
                    first_resp = await probe_client.post(
                        dedicated_url,
                        json={
                            "model": self.relevancy_filter_model_name,
                            "messages": [
                                {
                                    "role": "system",
                                    "content": (
                                        "You are a Chunk Relevancy Filter for legal retrieval. "
                                        "Reply ONLY YES or NO."
                                    ),
                                },
                                {
                                    "role": "user",
                                    "content": (
                                        f"Query: {primary_query}\n\n"
                                        f"Chunk:\n{candidates[0].get('content', '')[:800]}"
                                    ),
                                },
                            ],
                            "temperature": 0.0,
                        },
                        headers=filter_headers,
                    )
                if first_resp.status_code == 200:
                    async def eval_chunk(client: httpx.AsyncClient, chk: Dict[str, Any]):
                        content = chk.get("content", "").strip()
                        if len(content) < 30:
                            chk["filter_status"] = "REJECTED"
                            return None
                        resp = await client.post(
                            dedicated_url,
                            json={
                                "model": self.relevancy_filter_model_name,
                                "messages": [
                                    {
                                        "role": "system",
                                        "content": (
                                            "You are a Chunk Relevancy Filter for legal retrieval. "
                                            "Determine if the chunk is topically related to the query. "
                                            "Reply ONLY YES or NO."
                                        ),
                                    },
                                    {
                                        "role": "user",
                                        "content": f"Query: {primary_query}\n\nChunk:\n{content[:800]}",
                                    },
                                ],
                                "temperature": 0.0,
                            },
                            headers=filter_headers,
                            timeout=8.0,
                        )
                        if resp.status_code == 200:
                            ans = (
                                resp.json()["choices"][0]["message"]
                                .get("content", "")
                                .strip()
                                .upper()
                            )
                            if "YES" in ans:
                                chk["filter_status"] = "PASSED"
                                chk["filter_score"] = chk.get("primary_rerank_score", 0.0)
                                return chk
                            chk["filter_status"] = "REJECTED"
                            return None
                        chk["filter_status"] = "PASSED"
                        return chk

                    async with httpx.AsyncClient() as client:
                        results = await asyncio.gather(
                            *[eval_chunk(client, c) for c in candidates]
                        )
                    passed = [c for c in results if c is not None]
                    toks = sum(
                        (len(c.get("content", "")[:800]) + len(primary_query)) // 4
                        for c in candidates
                    )
                    return passed, "dedicated_llm", toks
            except Exception as e:
                logger.debug(f"Dedicated relevancy filter unreachable, falling back: {e}")

        # Fallback 1: Single batched LLM filter call via main LLM (fast, 1 roundtrip)
        if self.llm_api_key and self.llm_base_url:
            try:
                from nvidia_rag.rag_server.nodes.query_expander import (
                    _build_chat_llm,
                    _extract_token_counts,
                )
                from langchain_core.messages import HumanMessage, SystemMessage

                llm = _build_chat_llm(
                    model_name=self.llm_model_name,
                    api_key=self.llm_api_key,
                    base_url=self.llm_base_url,
                    temperature=0.0,
                    max_tokens=400,
                )
                numbered = []
                for idx, chk in enumerate(candidates):
                    snippet = chk.get("content", "").replace("\n", " ")[:420]
                    src = chk.get("metadata", {}).get("source", "")
                    numbered.append(f"[{idx}] ({src}) {snippet}")

                sys_msg = (
                    "You are a legal chunk relevancy filter. Given a user query and numbered excerpts "
                    "from Pakistani statutes/legal texts, return ONLY a JSON object with key "
                    '"relevant_indices" containing the list of integer indices that are relevant or '
                    "topically helpful to answer the query. Be inclusive of governing sections, "
                    "definitions, schedules, and rules."
                )
                usr_msg = f"Query: {primary_query}\n\nChunks:\n" + "\n".join(numbered)
                res = await llm.ainvoke(
                    [SystemMessage(content=sys_msg), HumanMessage(content=usr_msg)]
                )
                p_tok, c_tok = _extract_token_counts(res)
                toks = (p_tok + c_tok) or ((len(sys_msg) + len(usr_msg)) // 4)
                raw = res.content if hasattr(res, "content") else str(res)
                match = re.search(r"\{.*\}", raw, re.DOTALL)
                if match:
                    parsed = json.loads(match.group(0))
                    rel_indices = {
                        int(i)
                        for i in parsed.get("relevant_indices", [])
                        if isinstance(i, (int, str)) and str(i).isdigit()
                    }
                    passed = []
                    for idx, chk in enumerate(candidates):
                        if idx in rel_indices:
                            chk["filter_status"] = "PASSED"
                            chk["filter_score"] = chk.get("primary_rerank_score", 0.0)
                            passed.append(chk)
                        else:
                            chk["filter_status"] = "REJECTED"
                    return passed, "batched_llm_filter", toks
            except Exception as e:
                logger.warning(f"Batched LLM relevancy filter fallback to score threshold: {e}")

        # Fallback 2: Deterministic score threshold filter
        passed = []
        floor = min(0.35, self.filter_threshold)
        for chk in candidates:
            if chk.get("primary_rerank_score", 0.0) >= floor and len(chk.get("content", "").strip()) >= 30:
                chk["filter_status"] = "PASSED"
                chk["filter_score"] = chk.get("primary_rerank_score", 0.0)
                passed.append(chk)
            else:
                chk["filter_status"] = "REJECTED"
        return passed, "score_threshold", 0

    async def execute(
        self,
        queries: List[str],
        keywords: List[str],
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]:
        """
        Executes 4-Stage Multi-Stage Retrieval Pipeline:
        Stage 1: Hybrid Dense Vector + Sparse Text Search with Weighted RRF
        Stage 2: Primary Reranking Pass
        Stage 3: Relevancy Chunk Filtering Pass
        Stage 4: Secondary Precision Reranking & Confidence Thresholding
        """
        start_time = time.time()
        workflow_steps: List[Dict[str, Any]] = []
        token_breakdown = {
            "retrieval_dense_embedding_tokens": 0,
            "filter_model_tokens": 0,
            "rerank_model_tokens": 0,
            "total_retrieval_stage_tokens": 0,
        }

        primary_query = queries[0] if queries else ""
        client = self._get_qdrant_client()

        # ----------------------------------------------------------------------
        # STAGE 1: Hybrid Retrieval (Dense Vector + Sparse Keyword RRF)
        # ----------------------------------------------------------------------
        s1_start = time.time()
        rrf_scores: Dict[str, float] = {}
        all_chunks_by_id: Dict[str, Dict[str, Any]] = {}
        dense_hits_total = 0
        sparse_hits_total = 0
        retrieval_error: Optional[str] = None

        try:
            if client and client.collection_exists(self.collection_name):
                # 1A. Dense Vector Search
                embedder = build_embeddings_client(
                    model_name=self.embedding_model,
                    api_key=self.embedding_api_key,
                    base_url=self.embedding_base_url,
                    dimensions=self.embedding_dimension,
                )
                # Run sync/async embedding cleanly
                if hasattr(embedder, "aembed_documents"):
                    dense_vectors = await embedder.aembed_documents(queries)
                else:
                    dense_vectors = await asyncio.to_thread(
                        embedder.embed_documents, queries
                    )

                token_breakdown["retrieval_dense_embedding_tokens"] = sum(
                    max(1, len(q) // 4) for q in queries
                )

                dense_weight = self.hybrid_alpha
                sparse_weight = 1.0 - self.hybrid_alpha

                for i, _query in enumerate(queries):
                    q_vector = dense_vectors[i]
                    search_results = client.query_points(
                        collection_name=self.collection_name,
                        query=q_vector,
                        limit=min(self.primary_top_k, 50),
                    ).points
                    dense_hits_total += len(search_results)
                    for rank, res in enumerate(search_results, 1):
                        cid = str(res.id)
                        payload = res.payload or {}
                        content = (
                            payload.get("page_content")
                            or payload.get("content")
                            or payload.get("text", "")
                        )
                        src = (
                            payload.get("source")
                            or payload.get("file_path")
                            or payload.get("metadata", {}).get("source", "Unknown Source")
                        )
                        if isinstance(src, str) and ("\\" in src or "/" in src):
                            src = src.replace("\\", "/").split("/")[-1]
                        pg = payload.get("page") or payload.get("chunk_index", "-")

                        existing = all_chunks_by_id.get(cid)
                        best_dense = max(
                            float(res.score),
                            float(existing.get("dense_score", 0.0)) if existing else 0.0,
                        )
                        all_chunks_by_id[cid] = {
                            "chunk_id": cid,
                            "content": content,
                            "metadata": {
                                "source": src,
                                "page": pg,
                                "file_path": payload.get("file_path", ""),
                            },
                            "dense_score": best_dense,
                        }
                        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (
                            dense_weight / (self.rrf_k + rank)
                        )

                # 1B. Sparse / Keyword Full-Text Search in Qdrant (if payload index exists)
                if sparse_weight > 0.0:
                    search_terms = list(dict.fromkeys(keywords + queries))[:20]
                    filter_conditions = []
                    for kw in search_terms:
                        kw_clean = kw.strip()
                        if len(kw_clean) >= 2:
                            filter_conditions.append(
                                models.FieldCondition(
                                    key="page_content",
                                    match=models.MatchText(text=kw_clean),
                                )
                            )

                    if filter_conditions:
                        try:
                            sparse_points, _ = client.scroll(
                                collection_name=self.collection_name,
                                scroll_filter=models.Filter(should=filter_conditions),
                                limit=min(self.primary_top_k, 80),
                            )
                            sparse_hits_total = len(sparse_points)
                            for rank, res in enumerate(sparse_points, 1):
                                cid = str(res.id)
                                payload = res.payload or {}
                                content = (
                                    payload.get("page_content")
                                    or payload.get("content")
                                    or payload.get("text", "")
                                )
                                src = (
                                    payload.get("source")
                                    or payload.get("file_path")
                                    or payload.get("metadata", {}).get(
                                        "source", "Unknown Source"
                                    )
                                )
                                if isinstance(src, str) and ("\\" in src or "/" in src):
                                    src = src.replace("\\", "/").split("/")[-1]
                                pg = payload.get("page") or payload.get("chunk_index", "-")

                                if cid not in all_chunks_by_id:
                                    all_chunks_by_id[cid] = {
                                        "chunk_id": cid,
                                        "content": content,
                                        "metadata": {
                                            "source": src,
                                            "page": pg,
                                            "file_path": payload.get("file_path", ""),
                                        },
                                        "dense_score": 0.45,
                                    }
                                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (
                                    sparse_weight / (self.rrf_k + rank)
                                )
                        except Exception as sparse_err:
                            logger.debug(
                                f"Qdrant full-text sparse scroll skipped: {sparse_err}"
                            )
            else:
                retrieval_error = (
                    f"Qdrant collection '{self.collection_name}' not found or Qdrant unavailable."
                )
                logger.warning(retrieval_error)

        except Exception as e:
            retrieval_error = str(e)
            logger.warning(f"Hybrid retrieval encountered exception: {e}")

        for cid, chk in all_chunks_by_id.items():
            chk["rrf_score"] = round(rrf_scores.get(cid, 0.0), 6)

        ranked_cids = sorted(
            rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True
        )
        candidate_chunks = [
            all_chunks_by_id[cid] for cid in ranked_cids[: min(len(ranked_cids), 40)]
        ]

        s1_time = round((time.time() - s1_start) * 1000, 2)
        workflow_steps.append(
            {
                "stage": "1_hybrid_retrieval_and_rrf",
                "candidate_count": len(candidate_chunks),
                "dense_hits": dense_hits_total,
                "sparse_hits": sparse_hits_total,
                "error": retrieval_error,
                "execution_time_ms": s1_time,
            }
        )

        # ----------------------------------------------------------------------
        # STAGE 2: Primary Reranking Pass
        # ----------------------------------------------------------------------
        s2_start = time.time()
        primary_mode = "lexical_hybrid_calibration"
        if candidate_chunks:
            docs = [c["content"] for c in candidate_chunks]
            rr_scores = await self._call_rerank_endpoint(
                base_url=self.primary_rerank_base_url,
                api_key=self.primary_rerank_api_key,
                model=self.primary_rerank_model,
                query=primary_query,
                documents=docs,
            )
            if rr_scores:
                primary_mode = self.primary_rerank_model
                for idx, score in rr_scores:
                    if 0 <= idx < len(candidate_chunks):
                        candidate_chunks[idx][
                            "primary_rerank_score"
                        ] = self._calibrate_rerank_score(score)
                for item in candidate_chunks:
                    item.setdefault(
                        "primary_rerank_score",
                        self._compute_lexical_hybrid_score(
                            item, primary_query, keywords
                        ),
                    )
            else:
                for item in candidate_chunks:
                    item["primary_rerank_score"] = self._compute_lexical_hybrid_score(
                        item, primary_query, keywords
                    )

        candidate_chunks.sort(
            key=lambda x: x.get("primary_rerank_score", x.get("dense_score", 0.0)),
            reverse=True,
        )
        pre_filtered_candidate_chunks = candidate_chunks[
            : min(20, len(candidate_chunks))
        ]

        s2_time = round((time.time() - s2_start) * 1000, 2)
        if primary_mode != "lexical_hybrid_calibration":
            token_breakdown["rerank_model_tokens"] += sum(
                len(c["content"]) // 4 for c in candidate_chunks
            )
        workflow_steps.append(
            {
                "stage": "2_primary_rerank",
                "rerank_model": primary_mode,
                "pre_filtered_count": len(pre_filtered_candidate_chunks),
                "execution_time_ms": s2_time,
            }
        )

        # ----------------------------------------------------------------------
        # STAGE 3: Relevancy & Quality Chunk Filtering Pass
        # ----------------------------------------------------------------------
        s3_start = time.time()
        filtered_chunks, filter_mode, filter_tokens_used = (
            await self._llm_batch_relevancy_filter(
                primary_query, pre_filtered_candidate_chunks
            )
        )
        token_breakdown["filter_model_tokens"] = filter_tokens_used
        s3_time = round((time.time() - s3_start) * 1000, 2)
        workflow_steps.append(
            {
                "stage": "3_relevancy_chunk_filtering",
                "relevancy_filter_model": filter_mode,
                "passed_chunks": len(filtered_chunks),
                "rejected_chunks": len(pre_filtered_candidate_chunks)
                - len(filtered_chunks),
                "execution_time_ms": s3_time,
            }
        )

        # ----------------------------------------------------------------------
        # STAGE 4: Secondary Precision Reranking Pass & Confidence Threshold
        # ----------------------------------------------------------------------
        s4_start = time.time()
        secondary_mode = "lexical_hybrid_calibration"
        if filtered_chunks:
            docs = [c["content"] for c in filtered_chunks]
            sec_scores = await self._call_rerank_endpoint(
                base_url=self.secondary_rerank_base_url,
                api_key=self.secondary_rerank_api_key,
                model=self.secondary_rerank_model,
                query=primary_query,
                documents=docs,
            )
            if sec_scores:
                secondary_mode = self.secondary_rerank_model
                for idx, score in sec_scores:
                    if 0 <= idx < len(filtered_chunks):
                        filtered_chunks[idx][
                            "final_rerank_score"
                        ] = self._calibrate_rerank_score(score)
                for item in filtered_chunks:
                    item.setdefault(
                        "final_rerank_score", item.get("primary_rerank_score", 0.0)
                    )
            else:
                for item in filtered_chunks:
                    item["final_rerank_score"] = item.get("primary_rerank_score", 0.0)

            filtered_chunks.sort(
                key=lambda x: x.get("final_rerank_score", 0.0), reverse=True
            )
            # Apply minimum floor threshold (keep chunks >= threshold, or if LLM already
            # vetted them, keep >= 0.30 so relevant low-cosine keyword matches aren't lost)
            min_floor = (
                0.30
                if filter_mode in ("dedicated_llm", "batched_llm_filter")
                else self.filter_threshold
            )
            qualified = [
                c
                for c in filtered_chunks
                if c.get("final_rerank_score", 0.0) >= min_floor
            ]
            final_chunks = qualified[: self.final_top_k]
        else:
            final_chunks = []

        # Mirror final_rerank_score into `score` for frontend compatibility
        for chk in final_chunks:
            chk["score"] = chk.get("final_rerank_score", chk.get("dense_score", 0.0))

        s4_time = round((time.time() - s4_start) * 1000, 2)
        if secondary_mode != "lexical_hybrid_calibration":
            token_breakdown["rerank_model_tokens"] += sum(
                len(c["content"]) // 4 for c in filtered_chunks
            )
        workflow_steps.append(
            {
                "stage": "4_secondary_precision_rerank",
                "secondary_rerank_model": secondary_mode,
                "final_top_k": len(final_chunks),
                "execution_time_ms": s4_time,
            }
        )

        token_breakdown["total_retrieval_stage_tokens"] = (
            token_breakdown["retrieval_dense_embedding_tokens"]
            + token_breakdown["filter_model_tokens"]
            + token_breakdown["rerank_model_tokens"]
        )

        overall_time = round((time.time() - start_time) * 1000, 2)
        retrieval_workflow = {
            "step": "multi_stage_retrieval",
            "total_retrieval_time_ms": overall_time,
            "sub_stages": workflow_steps,
            "counts": {
                "initial_retrieved": len(candidate_chunks),
                "after_filter": len(filtered_chunks),
                "final_selected": len(final_chunks),
            },
        }

        return final_chunks, retrieval_workflow, token_breakdown
