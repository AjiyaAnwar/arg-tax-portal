import hashlib
import logging
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, List

from celery import Celery
from dotenv import load_dotenv
from qdrant_client import QdrantClient, models
import redis

# Ensure src/ is importable whether invoked from backend/ or backend/scripts/
BACKEND_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BACKEND_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

load_dotenv(BACKEND_DIR / ".env")

from nvidia_rag.rag_server.nodes.retrieval_engine import build_embeddings_client
from nvidia_rag.utils.env_utils import get_env_int, get_env_str

logger = logging.getLogger(__name__)

REDIS_URL = get_env_str("REDIS_URL", "redis://localhost:6379/0")
redis_client = redis.Redis.from_url(REDIS_URL)

# Initialize Celery Worker App
celery_app = Celery("embedding_tasks", broker=REDIS_URL, backend=REDIS_URL)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
)


def get_qdrant_client() -> QdrantClient:
    qdrant_host = get_env_str("QDRANT_HOST", "localhost")
    qdrant_port = get_env_int("QDRANT_PORT", 6335)
    qdrant_api_key = get_env_str("QDRANT_API_KEY", "")
    return QdrantClient(
        url=f"http://{qdrant_host}:{qdrant_port}",
        api_key=qdrant_api_key if qdrant_api_key else None,
        https=False,
        check_compatibility=False,
        timeout=30,
    )


def ensure_collection_and_indexes(
    qdrant_client: QdrantClient, collection_name: str, vector_dim: int
) -> None:
    """Create Qdrant collection (if absent) and ensure full-text/source payload indexes."""
    if not qdrant_client.collection_exists(collection_name):
        try:
            qdrant_client.create_collection(
                collection_name=collection_name,
                vectors_config=models.VectorParams(
                    size=vector_dim, distance=models.Distance.COSINE
                ),
            )
        except Exception:
            pass  # race-condition safe across workers

    # Ensure full-text index on page_content for hybrid sparse search
    for field_name, schema in [
        ("page_content", models.PayloadSchemaType.TEXT),
        ("source", models.PayloadSchemaType.KEYWORD),
        ("file_hash", models.PayloadSchemaType.KEYWORD),
    ]:
        try:
            qdrant_client.create_payload_index(
                collection_name=collection_name,
                field_name=field_name,
                field_schema=schema,
            )
        except Exception:
            pass


@celery_app.task(name="tasks.embed_and_upsert_chunk_batch", bind=True, max_retries=3)
def embed_and_upsert_chunk_batch(
    self, batch_chunks: List[Dict[str, Any]], collection_name: str
):
    """
    Celery task that receives a batch of text chunks, generates dense embeddings,
    and upserts vector points to Qdrant concurrently.
    """
    if not batch_chunks:
        return 0

    embedding_model_name = get_env_str("EMBEDDING_MODEL_NAME", "bge-m3-mlx-fp16")
    embedding_api_key = get_env_str("EMBEDDING_API_KEY", "")
    embedding_base_url = get_env_str(
        "EMBEDDING_BASE_URL", "https://integrate.api.nvidia.com/v1"
    )
    embedding_dimension = get_env_int("EMBEDDING_DIMENSION", 1024)

    try:
        qdrant_client = get_qdrant_client()
        embedder = build_embeddings_client(
            model_name=embedding_model_name,
            api_key=embedding_api_key,
            base_url=embedding_base_url,
            dimensions=embedding_dimension,
        )

        texts = [item["content"] for item in batch_chunks]
        embeddings = embedder.embed_documents(texts)

        if not embeddings:
            return 0

        vector_dim = len(embeddings[0])
        ensure_collection_and_indexes(qdrant_client, collection_name, vector_dim)

        points = [
            models.PointStruct(
                id=item["chunk_id"],
                vector=vec,
                payload=item["metadata"],
            )
            for item, vec in zip(batch_chunks, embeddings)
        ]

        qdrant_client.upsert(collection_name=collection_name, points=points)

        # Update SQLite progress tracking
        try:
            db_path = BACKEND_DIR / "tmp-data" / "embedding_progress.db"
            if db_path.exists():
                file_increments: Dict[str, int] = {}
                for item in batch_chunks:
                    source_file = item["metadata"]["source"]
                    file_increments[source_file] = (
                        file_increments.get(source_file, 0) + 1
                    )

                conn = sqlite3.connect(str(db_path), timeout=30)
                c = conn.cursor()
                c.execute(
                    "UPDATE overall_progress SET completed_chunks = completed_chunks + ?",
                    (len(points),),
                )
                for filename, count in file_increments.items():
                    c.execute(
                        "UPDATE file_progress SET completed_chunks = completed_chunks + ? WHERE filename = ?",
                        (count, filename),
                    )
                    c.execute(
                        "UPDATE file_progress SET status = 'in_progress' WHERE filename = ? AND completed_chunks > 0 AND completed_chunks < total_chunks",
                        (filename,),
                    )
                    c.execute(
                        "UPDATE file_progress SET status = 'completed' WHERE filename = ? AND completed_chunks >= total_chunks",
                        (filename,),
                    )
                conn.commit()
                conn.close()
        except Exception as se:
            logger.warning(f"Failed to update SQLite progress: {se}")

        logger.info(
            f"Worker processed batch of {len(points)} chunks into Qdrant ({collection_name})."
        )
        return len(points)

    except Exception as exc:
        logger.error(f"Batch embedding task failed: {exc}")
        if getattr(self, "request", None) and self.request.id:
            raise self.retry(exc=exc, countdown=2)
        raise exc
