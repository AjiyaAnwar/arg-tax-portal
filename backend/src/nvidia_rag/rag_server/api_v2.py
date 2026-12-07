import logging
import time
import uuid
from collections import defaultdict, deque
from typing import Any, Dict, List, Optional, Union

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field, field_validator

from nvidia_rag.rag_server.agentic_rag.custom_react_agent import CustomReActRAGAgent
from nvidia_rag.rag_server.services.attachment_extractor import process_attachments
from nvidia_rag.utils.env_utils import get_env_int, get_env_str
from nvidia_rag.utils.postgres_logger import postgres_audit_logger
from nvidia_rag.utils.security import SecurityShield

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v2", tags=["Custom Multi-Stage ReAct RAG Pipeline"])

VALID_ROLES = {"user", "human", "assistant", "ai", "bot", "system"}
MAX_ATTACHMENTS_PER_REQUEST = 10
MAX_HISTORY_MESSAGES = 200

# In-memory sliding-window rate limiter per user/IP
_rate_limit_buckets: Dict[str, deque] = defaultdict(deque)


def _enforce_rate_limit(client_key: str) -> None:
    limit = get_env_int("RATE_LIMIT_PER_MINUTE", 60)
    if limit <= 0:
        return
    now = time.time()
    bucket = _rate_limit_buckets[client_key]
    while bucket and now - bucket[0] > 60.0:
        bucket.popleft()
    if len(bucket) >= limit:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded ({limit} requests per minute). Please try again shortly.",
        )
    bucket.append(now)


# ------------------------------------------------------------------------------
# Request / Response Schemas
# ------------------------------------------------------------------------------
class FileAttachment(BaseModel):
    id: Optional[str] = Field(
        default=None, description="Unique identifier for the file attachment"
    )
    name: str = Field(
        ...,
        min_length=1,
        max_length=255,
        description="File name including extension (e.g. notice.pdf, invoice.png)",
    )
    type: Optional[str] = Field(
        default=None, description="Document type: document, image, text, word, pdf"
    )
    mime_type: Optional[str] = Field(
        default=None, description="MIME type of the attachment"
    )
    size: Optional[int] = Field(default=None, ge=0, description="File size in bytes")
    data_url: Optional[str] = Field(
        default=None, description="Data URL scheme (e.g. data:image/png;base64,...)"
    )
    base64: Optional[str] = Field(
        default=None, description="Base64-encoded file content string"
    )
    text_content: Optional[str] = Field(
        default=None, description="Pre-extracted plain text content if available"
    )


class ChatMessage(BaseModel):
    role: str = Field(
        ..., description="Role of the message author (system, user, assistant)"
    )
    content: str = Field(..., description="Content of the message")
    attachments: Optional[List[FileAttachment]] = Field(
        default=None, description="File attachments uploaded with this message"
    )

    @field_validator("role")
    @classmethod
    def validate_role(cls, v: str) -> str:
        if v.strip().lower() not in VALID_ROLES:
            raise ValueError(
                f"Invalid message role '{v}'. Must be one of: user, assistant, system."
            )
        return v.strip().lower()


class QueryRequest(BaseModel):
    query: Optional[str] = Field(
        default=None,
        description="User search query string",
        example="Explain the applicability of Section 111 of the Income Tax Ordinance, 2001.",
    )
    user_id: Optional[str] = Field(
        default="anonymous", description="User or session identifier"
    )
    session_id: Optional[str] = Field(default=None, description="Session identifier")
    conversation_id: Optional[str] = Field(
        default=None, description="Conversation identifier"
    )
    messages: Optional[List[Union[ChatMessage, Dict[str, Any]]]] = Field(
        default_factory=list,
        description="OpenAI-style list of messages for multi-turn conversation history",
    )
    chat_history: Optional[List[Union[ChatMessage, Dict[str, Any]]]] = Field(
        default_factory=list, description="Alias list for previous conversation history"
    )
    attachments: Optional[List[FileAttachment]] = Field(
        default=None,
        description="Top-level list of file attachments (PDFs, Word docs, images, text)",
    )
    files: Optional[List[FileAttachment]] = Field(
        default=None, description="Alias for attachments"
    )


class TokenBreakdown(BaseModel):
    query_expansion_tokens: Dict[str, Any]
    retrieval_stage_tokens: Dict[str, Any]
    agent_generation_tokens: Dict[str, Any]
    total_query_tokens: int


class StepWorkflowDetail(BaseModel):
    step_name: str
    execution_time_ms: float
    details: Dict[str, Any]


class AttachmentSummary(BaseModel):
    id: Optional[str] = None
    name: str
    type: Optional[str] = None
    mime_type: Optional[str] = None
    size: Optional[int] = 0
    page_count: Optional[int] = 1
    is_image: bool = False
    text_length: int = 0
    error: Optional[str] = None


class QueryResponse(BaseModel):
    query_id: str
    original_query: str
    sanitized_query: str
    expanded_keywords: List[str]
    retrieved_chunk_count: int
    filtered_chunk_count: int
    final_chunk_count: int
    retrieved_chunks: List[Dict[str, Any]] = Field(default_factory=list)
    web_search_used: bool
    final_response: str
    reasoning_content: Optional[str] = ""
    security_warnings: List[str]
    total_execution_time_ms: float
    token_usage: TokenBreakdown
    workflow_trace: List[StepWorkflowDetail]
    attachments_processed: List[AttachmentSummary] = Field(default_factory=list)


# Singleton ReAct Agent Instance
react_agent = CustomReActRAGAgent()


@router.get("/health", tags=["Health APIs"])
async def v2_health_check():
    """
    Comprehensive health check for the ARG Tax Agentic RAG stack:
    Qdrant, PostgreSQL, Redis, and configured LLM/Embedding endpoints.
    """
    import redis as redis_lib

    # 1. Qdrant health
    qdrant_status: Dict[str, Any] = {
        "host": react_agent.retrieval_node.qdrant_host,
        "port": react_agent.retrieval_node.qdrant_port,
        "collection": react_agent.retrieval_node.collection_name,
        "status": "unhealthy",
        "collection_exists": False,
        "points_count": 0,
    }
    try:
        client = react_agent.retrieval_node._get_qdrant_client()
        if client is not None:
            col_name = react_agent.retrieval_node.collection_name
            exists = client.collection_exists(col_name)
            qdrant_status["status"] = "healthy"
            qdrant_status["collection_exists"] = bool(exists)
            if exists:
                info = client.get_collection(col_name)
                qdrant_status["points_count"] = int(getattr(info, "points_count", 0) or 0)
    except Exception as qe:
        qdrant_status["error"] = str(qe)

    # 2. PostgreSQL health
    pg_status = await postgres_audit_logger.check_health()

    # 3. Redis health
    redis_url = get_env_str("REDIS_URL", "redis://localhost:6379/0")
    redis_status: Dict[str, Any] = {
        "url": SecurityShield.sanitize_output_response(redis_url),
        "status": "unhealthy",
    }
    try:
        r_client = redis_lib.Redis.from_url(redis_url, socket_connect_timeout=2)
        if r_client.ping():
            redis_status["status"] = "healthy"
        r_client.close()
    except Exception as re_err:
        redis_status["error"] = str(re_err)

    overall_healthy = (
        qdrant_status.get("status") == "healthy"
        and pg_status.get("status") == "healthy"
        and redis_status.get("status") == "healthy"
    )

    return {
        "status": "healthy" if overall_healthy else "degraded",
        "services": {
            "qdrant": qdrant_status,
            "postgresql": pg_status,
            "redis": redis_status,
        },
        "models": {
            "llm_model": get_env_str("LLM_MODEL_NAME", react_agent.model_name),
            "llm_base_url": get_env_str("LLM_BASE_URL", react_agent.base_url),
            "embedding_model": get_env_str(
                "EMBEDDING_MODEL_NAME", react_agent.retrieval_node.embedding_model
            ),
            "embedding_base_url": get_env_str(
                "EMBEDDING_BASE_URL", react_agent.retrieval_node.embedding_base_url
            ),
        },
    }


@router.post("/query", response_model=QueryResponse)
async def process_rag_query(request: QueryRequest, raw_request: Request):
    """
    Unified LangGraph ReAct RAG Query Endpoint with Multimodal & Attachment Support:
    Workflow: User input / Chat history / Attachments -> Security Sanitization ->
              Attachment Extraction (PDF/Word/Text/Vision Images) ->
              LangGraph ReAct Graph (Query Expansion -> Multi-Stage Knowledge Retrieval ->
              ReAct Reasoning Loop / Tool Calls / LLM Synthesis) ->
              Output Response + Token Breakdown + PostgreSQL Audit Logging.
    """
    start_time = time.time()
    query_id = f"query_{uuid.uuid4().hex[:12]}"

    effective_user_id = (request.user_id or "anonymous").strip() or "anonymous"
    effective_session_id = (
        request.session_id or request.conversation_id or effective_user_id
    ).strip()
    client_ip = raw_request.client.host if raw_request.client else "unknown"
    _enforce_rate_limit(f"{effective_user_id}:{client_ip}")

    # --------------------------------------------------------------------------
    # STEP 0A: Validate, Collect & Process File & Image Attachments
    # --------------------------------------------------------------------------
    att_start = time.time()
    all_attachments: List[Any] = []
    if request.attachments:
        all_attachments.extend(request.attachments)
    if request.files:
        all_attachments.extend(request.files)

    raw_messages = request.messages or request.chat_history or []
    if len(raw_messages) > MAX_HISTORY_MESSAGES:
        raise HTTPException(
            status_code=422,
            detail=f"Conversation history exceeds maximum of {MAX_HISTORY_MESSAGES} messages.",
        )

    # Validate raw message dicts & extract attachments embedded inside latest user turn
    formatted_messages: List[Dict[str, Any]] = []
    for m in raw_messages:
        if isinstance(m, dict):
            role = str(m.get("role", "")).strip().lower()
            content = m.get("content", "")
            if role not in VALID_ROLES:
                raise HTTPException(
                    status_code=422,
                    detail=f"Invalid message role '{role}'. Must be one of: user, assistant, system.",
                )
            if not isinstance(content, str):
                raise HTTPException(
                    status_code=422,
                    detail="Each message 'content' must be a string.",
                )
            formatted_messages.append(m)
        elif hasattr(m, "model_dump"):
            formatted_messages.append(m.model_dump())
        elif hasattr(m, "dict"):
            formatted_messages.append(m.dict())

    if formatted_messages:
        for m in reversed(formatted_messages):
            msg_role = str(m.get("role", "")).lower()
            msg_att = m.get("attachments")
            if msg_role in ["user", "human"] and msg_att:
                if not all_attachments:
                    all_attachments.extend(msg_att)
                break

    if len(all_attachments) > MAX_ATTACHMENTS_PER_REQUEST:
        raise HTTPException(
            status_code=422,
            detail=f"Too many attachments ({len(all_attachments)}). Maximum allowed is {MAX_ATTACHMENTS_PER_REQUEST}.",
        )

    attached_context, image_attachments, attachments_summary = process_attachments(
        all_attachments
    )
    att_time = round((time.time() - att_start) * 1000, 2)

    # --------------------------------------------------------------------------
    # STEP 0B: Extract & Validate Active User Query
    # --------------------------------------------------------------------------
    active_query = request.query.strip() if isinstance(request.query, str) else None
    if not active_query and formatted_messages:
        for m in reversed(formatted_messages):
            msg_role = str(m.get("role", "")).lower()
            msg_content = str(m.get("content", "")).strip()
            if msg_role in ["user", "human"] and msg_content:
                active_query = msg_content
                break

    if not active_query:
        if attached_context or image_attachments:
            active_query = (
                "Please review and analyze the attached document(s) and provide key "
                "legal implications under Pakistani tax and corporate law."
            )
        else:
            raise HTTPException(
                status_code=400,
                detail="Query cannot be empty. Provide a non-empty 'query', user message, or document attachment.",
            )

    # --------------------------------------------------------------------------
    # STEP 0C: Security Shield & Sanitization (Query + Attachment Text)
    # --------------------------------------------------------------------------
    s0_start = time.time()
    sanitized_query, security_warnings = SecurityShield.sanitize_user_input(active_query)
    if attached_context:
        attached_context, att_warnings = SecurityShield.sanitize_attachment_text(
            attached_context
        )
        for w in att_warnings:
            security_warnings.append(f"Attachment check: {w}")
    s0_time = round((time.time() - s0_start) * 1000, 2)

    if not sanitized_query:
        raise HTTPException(
            status_code=400,
            detail="Query contains no processable text after sanitization.",
        )

    # --------------------------------------------------------------------------
    # EXECUTE LANGGRAPH REACT AGENT GRAPH WITH ATTACHMENTS & VISION
    # --------------------------------------------------------------------------
    try:
        graph_state = await react_agent.invoke(
            query=active_query,
            sanitized_query=sanitized_query,
            user_id=effective_user_id,
            messages=formatted_messages,
            user_attachments_context=attached_context,
            image_attachments=image_attachments,
            attachments_summary=attachments_summary,
        )
    except Exception as exc:
        total_time_ms = round((time.time() - start_time) * 1000, 2)
        logger.exception("Unhandled error during ReAct RAG execution: %s", exc)
        safe_err = SecurityShield.sanitize_output_response(str(exc))
        await postgres_audit_logger.log_query_execution(
            query_id=query_id,
            user_id=effective_user_id,
            session_id=effective_session_id,
            original_query=active_query,
            expanded_keywords=[],
            retrieved_chunk_count=0,
            filtered_chunk_count=0,
            final_chunk_count=0,
            web_search_used=False,
            final_response="",
            step_workflow_details=[],
            token_usage_breakdown={},
            status="FAILED",
            error_message=safe_err,
            execution_time_ms=total_time_ms,
        )
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred while processing the legal query.",
        ) from exc

    # Post-process response output through security filter
    final_response = SecurityShield.sanitize_output_response(graph_state.final_response)
    reasoning_content = SecurityShield.sanitize_output_response(
        graph_state.reasoning_content
    )

    # Assemble workflow trace
    workflow_trace: List[StepWorkflowDetail] = []

    if attachments_summary:
        workflow_trace.append(
            StepWorkflowDetail(
                step_name="0_attachment_extraction",
                execution_time_ms=att_time,
                details={
                    "attachments_count": len(attachments_summary),
                    "images_count": len(image_attachments),
                    "attached_text_chars": len(attached_context),
                    "attachments": attachments_summary,
                },
            )
        )

    workflow_trace.append(
        StepWorkflowDetail(
            step_name="0_security_sanitization",
            execution_time_ms=s0_time,
            details={
                "input_length": len(active_query),
                "sanitized_length": len(sanitized_query),
                "warnings": security_warnings,
            },
        )
    )

    for wt in graph_state.workflow_trace:
        workflow_trace.append(
            StepWorkflowDetail(
                step_name=wt.get("step_name", "unknown_step"),
                execution_time_ms=wt.get("execution_time_ms", 0.0),
                details=wt.get("details", {}),
            )
        )

    total_time_ms = round((time.time() - start_time) * 1000, 2)

    # Extract Real Chunk Counts from Workflow Trace
    retrieved_count = len(graph_state.retrieved_chunks)
    filtered_count = retrieved_count
    final_count = retrieved_count
    for wt in graph_state.workflow_trace:
        if "retrieval" in wt.get("step_name", ""):
            counts = wt.get("details", {}).get("counts", {})
            if counts:
                retrieved_count = counts.get("initial_retrieved", retrieved_count)
                filtered_count = counts.get("after_filter", filtered_count)
                final_count = counts.get("final_selected", final_count)

    # Format Token Breakdown
    toks = graph_state.tokens_breakdown
    query_exp_toks = toks.get(
        "query_expansion_tokens",
        {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    )
    agent_gen_toks = toks.get(
        "agent_generation_tokens",
        {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    )
    retrieval_stage_toks = toks.get("retrieval_stage_tokens", {})
    if isinstance(retrieval_stage_toks, dict):
        retrieval_total = int(retrieval_stage_toks.get("total_retrieval_stage_tokens", 0))
    else:
        retrieval_total = int(retrieval_stage_toks or 0)

    token_breakdown = TokenBreakdown(
        query_expansion_tokens=query_exp_toks
        if isinstance(query_exp_toks, dict)
        else {"total_tokens": query_exp_toks},
        retrieval_stage_tokens=retrieval_stage_toks
        if isinstance(retrieval_stage_toks, dict)
        else {"total_retrieval_tokens": retrieval_total},
        agent_generation_tokens=agent_gen_toks
        if isinstance(agent_gen_toks, dict)
        else {"total_tokens": agent_gen_toks},
        total_query_tokens=(
            query_exp_toks.get("total_tokens", 0)
            if isinstance(query_exp_toks, dict)
            else 0
        )
        + retrieval_total
        + (
            agent_gen_toks.get("total_tokens", 0)
            if isinstance(agent_gen_toks, dict)
            else 0
        ),
    )

    # Asynchronously log audit trail to PostgreSQL
    try:
        await postgres_audit_logger.log_query_execution(
            query_id=query_id,
            user_id=effective_user_id,
            session_id=effective_session_id,
            original_query=active_query,
            expanded_keywords=graph_state.keywords,
            retrieved_chunk_count=retrieved_count,
            filtered_chunk_count=filtered_count,
            final_chunk_count=final_count,
            web_search_used=graph_state.web_search_used,
            final_response=final_response,
            step_workflow_details=[wt.model_dump() for wt in workflow_trace],
            token_usage_breakdown=token_breakdown.model_dump(),
            execution_time_ms=total_time_ms,
        )
    except Exception as e:
        logger.warning(f"PostgreSQL async audit logging error: {e}")

    processed_summaries = [AttachmentSummary(**item) for item in attachments_summary]

    return QueryResponse(
        query_id=query_id,
        original_query=active_query,
        sanitized_query=sanitized_query,
        expanded_keywords=graph_state.keywords,
        retrieved_chunk_count=retrieved_count,
        filtered_chunk_count=filtered_count,
        final_chunk_count=final_count,
        retrieved_chunks=graph_state.retrieved_chunks,
        web_search_used=graph_state.web_search_used,
        final_response=final_response,
        reasoning_content=reasoning_content,
        security_warnings=security_warnings,
        total_execution_time_ms=total_time_ms,
        token_usage=token_breakdown,
        workflow_trace=workflow_trace,
        attachments_processed=processed_summaries,
    )
