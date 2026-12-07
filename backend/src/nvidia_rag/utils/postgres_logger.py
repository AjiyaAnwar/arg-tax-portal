import asyncio
import json
import logging
import time
from typing import Any, Dict, List, Optional

import asyncpg

from nvidia_rag.utils.env_utils import get_env_int, get_env_str
from nvidia_rag.utils.security import SecurityShield

logger = logging.getLogger(__name__)

CREATE_AUDIT_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS query_audit_logs (
    id SERIAL PRIMARY KEY,
    query_id VARCHAR(64) UNIQUE NOT NULL,
    user_id VARCHAR(128) DEFAULT 'anonymous',
    session_id VARCHAR(128),
    original_query TEXT NOT NULL,
    expanded_keywords JSONB,
    retrieved_chunk_count INT DEFAULT 0,
    filtered_chunk_count INT DEFAULT 0,
    final_chunk_count INT DEFAULT 0,
    web_search_used BOOLEAN DEFAULT FALSE,
    final_response TEXT,
    step_workflow_details JSONB,
    token_usage_breakdown JSONB,
    status VARCHAR(32) DEFAULT 'SUCCESS',
    error_message TEXT,
    execution_time_ms FLOAT,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

ALTER TABLE query_audit_logs ADD COLUMN IF NOT EXISTS session_id VARCHAR(128);
CREATE INDEX IF NOT EXISTS idx_query_audit_logs_query_id ON query_audit_logs(query_id);
CREATE INDEX IF NOT EXISTS idx_query_audit_logs_user_id ON query_audit_logs(user_id);
CREATE INDEX IF NOT EXISTS idx_query_audit_logs_session_id ON query_audit_logs(session_id);
CREATE INDEX IF NOT EXISTS idx_query_audit_logs_created_at ON query_audit_logs(created_at);
"""


class PostgresAuditLogger:
    def __init__(self):
        self.pool: Optional[asyncpg.Pool] = None
        self._init_lock = asyncio.Lock()

    def _load_config(self) -> Dict[str, Any]:
        return {
            "host": get_env_str("POSTGRES_HOST", "localhost"),
            "port": get_env_int("POSTGRES_PORT", 5432),
            "database": get_env_str("POSTGRES_DB", "rag_audit_db"),
            "user": get_env_str("POSTGRES_USER", "rag_admin"),
            "password": get_env_str("POSTGRES_PASSWORD", ""),
            "ssl_mode": get_env_str("POSTGRES_SSL_MODE", "prefer").lower(),
        }

    async def initialize(self) -> bool:
        """Initialize database connection pool and ensure audit tables exist."""
        async with self._init_lock:
            if self.pool is not None:
                return True
            cfg = self._load_config()
            if not cfg["password"]:
                logger.warning(
                    "POSTGRES_PASSWORD is not configured; PostgreSQL audit logging disabled."
                )
                return False

            ssl_arg: Any = None
            if cfg["ssl_mode"] in ("disable", "false", "0"):
                ssl_arg = False
            elif cfg["ssl_mode"] in ("require", "verify-ca", "verify-full"):
                ssl_arg = "require"
            else:
                ssl_arg = "prefer"

            try:
                self.pool = await asyncpg.create_pool(
                    host=cfg["host"],
                    port=cfg["port"],
                    database=cfg["database"],
                    user=cfg["user"],
                    password=cfg["password"],
                    ssl=ssl_arg,
                    min_size=1,
                    max_size=10,
                    command_timeout=60,
                )
                async with self.pool.acquire() as conn:
                    await conn.execute(CREATE_AUDIT_TABLE_SQL)
                logger.info(
                    "PostgreSQL Audit Logger initialized successfully (%s:%s/%s).",
                    cfg["host"],
                    cfg["port"],
                    cfg["database"],
                )
                return True
            except Exception as e:
                logger.warning(
                    "PostgreSQL connection initialization failed: %s. Falling back to standard log files.",
                    e,
                )
                self.pool = None
                return False

    async def check_health(self) -> Dict[str, Any]:
        """Check PostgreSQL connectivity and latency."""
        cfg = self._load_config()
        url = f"postgresql://{cfg['host']}:{cfg['port']}/{cfg['database']}"
        start = time.time()
        try:
            ready = await self.initialize()
            if not ready or not self.pool:
                return {
                    "service": "PostgreSQL",
                    "url": url,
                    "status": "unhealthy",
                    "latency_ms": round((time.time() - start) * 1000, 2),
                    "error": "Pool not initialized (check host/port/credentials).",
                }
            async with self.pool.acquire() as conn:
                await conn.fetchval("SELECT 1")
            return {
                "service": "PostgreSQL",
                "url": url,
                "status": "healthy",
                "latency_ms": round((time.time() - start) * 1000, 2),
                "error": None,
            }
        except Exception as e:
            return {
                "service": "PostgreSQL",
                "url": url,
                "status": "error",
                "latency_ms": round((time.time() - start) * 1000, 2),
                "error": str(e),
            }

    async def log_query_execution(
        self,
        query_id: str,
        user_id: str,
        original_query: str,
        expanded_keywords: List[str],
        retrieved_chunk_count: int,
        filtered_chunk_count: int,
        final_chunk_count: int,
        web_search_used: bool,
        final_response: str,
        step_workflow_details: List[Dict[str, Any]],
        token_usage_breakdown: Dict[str, Any],
        status: str = "SUCCESS",
        error_message: Optional[str] = None,
        execution_time_ms: float = 0.0,
        session_id: Optional[str] = None,
    ):
        """Log structured audit trace of query execution to PostgreSQL."""
        safe_query = SecurityShield.sanitize_output_response(original_query)
        safe_response = SecurityShield.sanitize_output_response(final_response)

        log_entry = {
            "query_id": query_id,
            "user_id": user_id,
            "session_id": session_id,
            "original_query": safe_query,
            "expanded_keywords": expanded_keywords,
            "retrieved_chunk_count": retrieved_chunk_count,
            "filtered_chunk_count": filtered_chunk_count,
            "final_chunk_count": final_chunk_count,
            "web_search_used": web_search_used,
            "status": status,
            "execution_time_ms": execution_time_ms,
        }
        # Log structured metadata without dumping full confidential response bodies into stdout logs
        logger.info(f"AUDIT_TRACE [{query_id}]: {json.dumps(log_entry, default=str)}")

        if not self.pool:
            await self.initialize()
        if not self.pool:
            return

        try:
            async with self.pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO query_audit_logs (
                        query_id, user_id, session_id, original_query, expanded_keywords,
                        retrieved_chunk_count, filtered_chunk_count, final_chunk_count,
                        web_search_used, final_response, step_workflow_details,
                        token_usage_breakdown, status, error_message, execution_time_ms
                    ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15)
                    ON CONFLICT (query_id) DO UPDATE SET
                        final_response = EXCLUDED.final_response,
                        step_workflow_details = EXCLUDED.step_workflow_details,
                        token_usage_breakdown = EXCLUDED.token_usage_breakdown,
                        status = EXCLUDED.status,
                        error_message = EXCLUDED.error_message,
                        execution_time_ms = EXCLUDED.execution_time_ms;
                    """,
                    query_id,
                    user_id,
                    session_id,
                    safe_query,
                    json.dumps(expanded_keywords),
                    retrieved_chunk_count,
                    filtered_chunk_count,
                    final_chunk_count,
                    web_search_used,
                    safe_response,
                    json.dumps(step_workflow_details),
                    json.dumps(token_usage_breakdown),
                    status,
                    error_message,
                    execution_time_ms,
                )
        except Exception as e:
            logger.error(f"Failed to insert audit record into PostgreSQL: {e}")

    async def close(self):
        if self.pool:
            await self.pool.close()
            self.pool = None


# Global singleton logger instance
postgres_audit_logger = PostgresAuditLogger()
