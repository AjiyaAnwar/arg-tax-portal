#!/usr/bin/env python3
"""
Folder & File Document Embedder & Indexer for Qdrant Vector Storage.
Ingests PDF, TXT, MD, DOCX files from a directory or individual file paths,
supports duplicate/change detection via SHA-256 content hashes, generates dense
embeddings, and stores chunked vectors + full-text payload indexes in Qdrant.
"""

import argparse
import hashlib
import json
import logging
import os
import sqlite3
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import models

# Ensure backend/src and backend/scripts are on sys.path
SCRIPTS_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPTS_DIR.parent
SRC_DIR = BACKEND_DIR / "src"
for p in (str(SCRIPTS_DIR), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

load_dotenv(BACKEND_DIR / ".env")

from celery_worker import (
    celery_app,
    embed_and_upsert_chunk_batch,
    ensure_collection_and_indexes,
    get_qdrant_client,
)
from nvidia_rag.utils.env_utils import get_env_int, get_env_str

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

VALID_EXTENSIONS = {".pdf", ".txt", ".md", ".docx", ".json", ".yaml", ".yml", ".rst"}


def compute_file_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def extract_text_from_file(file_path: Path) -> str:
    """Extract text from PDF, DOCX, TXT, MD, or structured text files."""
    ext = file_path.suffix.lower()
    text = ""

    try:
        if ext == ".pdf":
            try:
                import fitz

                doc = fitz.open(str(file_path))
                pages_text = [p.get_text().strip() for p in doc if p.get_text().strip()]
                text = "\n\n".join(pages_text)
            except Exception:
                from pdfplumber import open as open_pdf

                with open_pdf(file_path) as pdf:
                    pages_text = [
                        (p.extract_text() or "").strip()
                        for p in pdf.pages
                        if (p.extract_text() or "").strip()
                    ]
                    text = "\n\n".join(pages_text)
        elif ext == ".docx":
            import docx

            doc = docx.Document(str(file_path))
            parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
            for table in doc.tables:
                for row in table.rows:
                    cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                    if any(cells):
                        parts.append(" | ".join(cells))
            text = "\n\n".join(parts)
        elif ext in {".txt", ".md", ".json", ".yaml", ".yml", ".py", ".rst"}:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
        else:
            logger.warning(
                f"Unsupported file extension '{ext}' for file {file_path.name}. Skipping."
            )
    except Exception as e:
        logger.error(f"Error reading {file_path}: {e}")
        raise

    return text


def get_existing_source_hashes(
    qdrant_client, collection_name: str
) -> Dict[str, Optional[str]]:
    """Return mapping of {source_filename: file_hash} currently stored in Qdrant."""
    if not qdrant_client.collection_exists(collection_name):
        return {}
    existing: Dict[str, Optional[str]] = {}
    offset = None
    while True:
        points, offset = qdrant_client.scroll(
            collection_name=collection_name,
            limit=250,
            offset=offset,
            with_payload=["source", "file_hash"],
            with_vectors=False,
        )
        for pt in points:
            payload = pt.payload or {}
            src = payload.get("source")
            if src and src not in existing:
                existing[src] = payload.get("file_hash")
        if offset is None:
            break
    return existing


def delete_source_chunks(
    qdrant_client, collection_name: str, source_name: str
) -> None:
    """Remove old chunks for a source file before re-ingesting an updated version."""
    if not qdrant_client.collection_exists(collection_name):
        return
    qdrant_client.delete(
        collection_name=collection_name,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="source", match=models.MatchValue(value=source_name)
                    )
                ]
            )
        ),
    )


def print_status(collection_name: Optional[str] = None) -> None:
    """Inspect Qdrant collection & SQLite progress status."""
    collection_name = collection_name or get_env_str(
        "QDRANT_COLLECTION_NAME", "rag_knowledge_base"
    )
    qdrant_client = get_qdrant_client()
    exists = qdrant_client.collection_exists(collection_name)
    report: Dict[str, Any] = {
        "collection": collection_name,
        "collection_exists": exists,
        "points_count": 0,
        "indexed_sources": [],
    }
    if exists:
        info = qdrant_client.get_collection(collection_name)
        report["points_count"] = int(getattr(info, "points_count", 0) or 0)
        hashes = get_existing_source_hashes(qdrant_client, collection_name)
        report["indexed_sources"] = sorted(hashes.keys())
        report["indexed_source_count"] = len(hashes)

    db_path = BACKEND_DIR / "tmp-data" / "embedding_progress.db"
    if db_path.exists():
        conn = sqlite3.connect(str(db_path), timeout=10)
        c = conn.cursor()
        try:
            c.execute(
                "SELECT status, total_chunks, completed_chunks, collection FROM overall_progress"
            )
            row = c.fetchone()
            if row:
                report["last_run"] = {
                    "status": row[0],
                    "total_chunks": row[1],
                    "completed_chunks": row[2],
                    "collection": row[3],
                }
        except Exception:
            pass
        conn.close()

    print(json.dumps(report, indent=2))


def embed_and_index_folder(
    folder_path: Optional[str] = None,
    file_paths: Optional[List[str]] = None,
    collection_name: Optional[str] = None,
    chunk_size: int = 1200,
    chunk_overlap: int = 150,
    batch_size: int = 32,
    max_workers: int = 8,
    recreate_collection: bool = False,
    skip_existing: bool = True,
    force_reingest: bool = False,
) -> Dict[str, Any]:
    """Chunk files, detect unchanged/updated documents, compute dense embeddings, and upsert into Qdrant."""
    collection_name = collection_name or get_env_str(
        "QDRANT_COLLECTION_NAME", "rag_knowledge_base"
    )
    qdrant_client = get_qdrant_client()

    # Discover target files
    files: List[Path] = []
    if file_paths:
        for fp in file_paths:
            p = Path(fp)
            if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS:
                files.append(p)
            else:
                logger.warning(f"Skipping invalid or unsupported file: {fp}")
    elif folder_path:
        folder = Path(folder_path)
        if not folder.exists() or not folder.is_dir():
            logger.error(f"Target folder '{folder_path}' does not exist or is not a directory.")
            sys.exit(1)
        files = sorted(
            f
            for f in folder.glob("**/*")
            if f.is_file() and f.suffix.lower() in VALID_EXTENSIONS
        )

    if not files:
        logger.warning("No supported document files found to ingest.")
        return {"discovered": 0, "processed": 0, "skipped": 0, "failed": [], "upserted": 0}

    logger.info(f"Discovered {len(files)} document file(s) for collection '{collection_name}'.")

    # Handle --recreate explicitly
    if recreate_collection and qdrant_client.collection_exists(collection_name):
        logger.info(f"Recreating collection '{collection_name}'...")
        qdrant_client.delete_collection(collection_name)

    existing_hashes: Dict[str, Optional[str]] = {}
    if not recreate_collection and skip_existing and not force_reingest:
        existing_hashes = get_existing_source_hashes(qdrant_client, collection_name)
        if existing_hashes:
            logger.info(
                f"Found {len(existing_hashes)} already-indexed document(s) in '{collection_name}'."
            )

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )

    all_prepared_chunks: List[Dict[str, Any]] = []
    skipped_files: List[str] = []
    failed_files: List[Dict[str, str]] = []
    processed_files: List[str] = []

    for file_path in files:
        try:
            file_hash = compute_file_sha256(file_path)
            if (
                not force_reingest
                and skip_existing
                and file_path.name in existing_hashes
            ):
                old_hash = existing_hashes[file_path.name]
                if old_hash == file_hash or old_hash is None:
                    skipped_files.append(file_path.name)
                    continue
                logger.info(
                    f"Detected update in '{file_path.name}'; removing stale chunks before re-ingesting."
                )
                delete_source_chunks(qdrant_client, collection_name, file_path.name)

            if force_reingest and file_path.name in existing_hashes:
                delete_source_chunks(qdrant_client, collection_name, file_path.name)

            content = extract_text_from_file(file_path)
            if not content.strip():
                logger.info(f"File '{file_path.name}' is empty. Skipping.")
                skipped_files.append(file_path.name)
                continue

            chunks = text_splitter.split_text(content)
            logger.info(f"File '{file_path.name}' -> {len(chunks)} chunk(s).")
            processed_files.append(file_path.name)

            for idx, chunk in enumerate(chunks):
                chunk_id_str = f"{file_path.name}_{idx}_{file_hash[:12]}"
                chunk_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id_str))

                all_prepared_chunks.append(
                    {
                        "chunk_id": chunk_uuid,
                        "content": chunk,
                        "metadata": {
                            "source": file_path.name,
                            "file_path": str(file_path),
                            "file_hash": file_hash,
                            "chunk_index": idx,
                            "total_chunks": len(chunks),
                            "page_content": chunk,
                        },
                    }
                )
        except Exception as file_err:
            logger.error(f"Failed processing '{file_path.name}': {file_err}")
            failed_files.append({"file": file_path.name, "error": str(file_err)})

    if not all_prepared_chunks:
        logger.info(
            f"No new or updated chunks to ingest (skipped={len(skipped_files)}, failed={len(failed_files)})."
        )
        return {
            "discovered": len(files),
            "processed": len(processed_files),
            "skipped": len(skipped_files),
            "failed": failed_files,
            "upserted": 0,
        }

    total_chunks = len(all_prepared_chunks)
    batches = [
        all_prepared_chunks[i : i + batch_size]
        for i in range(0, total_chunks, batch_size)
    ]
    logger.info(
        f"Prepared {total_chunks} chunk(s) across {len(batches)} batch(es) (batch_size={batch_size})."
    )

    # Ensure collection & indexes exist up-front before parallel workers start
    embedding_dim = get_env_int("EMBEDDING_DIMENSION", 1024)
    ensure_collection_and_indexes(qdrant_client, collection_name, embedding_dim)

    # Initialize SQLite progress
    db_path = BACKEND_DIR / "tmp-data" / "embedding_progress.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        file_chunk_totals: Dict[str, int] = {}
        for chunk in all_prepared_chunks:
            src = chunk["metadata"]["source"]
            file_chunk_totals[src] = file_chunk_totals.get(src, 0) + 1

        conn = sqlite3.connect(str(db_path), timeout=30)
        c = conn.cursor()
        c.execute("DROP TABLE IF EXISTS overall_progress")
        c.execute("DROP TABLE IF EXISTS file_progress")
        c.execute(
            "CREATE TABLE overall_progress (status TEXT, total_chunks INTEGER, completed_chunks INTEGER, collection TEXT)"
        )
        c.execute(
            "CREATE TABLE file_progress (filename TEXT PRIMARY KEY, total_chunks INTEGER, completed_chunks INTEGER, status TEXT)"
        )
        c.execute(
            "INSERT INTO overall_progress VALUES ('running', ?, 0, ?)",
            (total_chunks, collection_name),
        )
        for filename, total in file_chunk_totals.items():
            c.execute(
                "INSERT INTO file_progress VALUES (?, ?, 0, 'not_started')",
                (filename, total),
            )
        conn.commit()
        conn.close()
    except Exception as se:
        logger.warning(f"Failed to initialize SQLite progress: {se}")

    total_upserted = 0
    batch_failures = 0
    try:
        use_celery = False
        try:
            ping_res = celery_app.control.inspect(timeout=1.0).ping()
            use_celery = bool(ping_res)
        except Exception:
            use_celery = False

        if use_celery:
            logger.info(
                f"Dispatching {len(batches)} batch(es) to active Celery workers (Redis)..."
            )
            async_results = [
                embed_and_upsert_chunk_batch.delay(batch, collection_name)
                for batch in batches
            ]
            for res in async_results:
                try:
                    total_upserted += int(res.get(timeout=300))
                except Exception as be:
                    batch_failures += 1
                    logger.error(f"Celery batch failed: {be}")
        else:
            logger.info(
                f"Processing {len(batches)} batch(es) with ThreadPoolExecutor (workers={max_workers})..."
            )
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = [
                    executor.submit(embed_and_upsert_chunk_batch, batch, collection_name)
                    for batch in batches
                ]
                for future in as_completed(futures):
                    try:
                        total_upserted += int(future.result())
                    except Exception as be:
                        batch_failures += 1
                        logger.error(f"Thread batch failed: {be}")

        status_final = "completed" if batch_failures == 0 else "completed_with_errors"
        try:
            conn = sqlite3.connect(str(db_path), timeout=30)
            c = conn.cursor()
            c.execute("UPDATE overall_progress SET status = ?", (status_final,))
            conn.commit()
            conn.close()
        except Exception:
            pass
    except Exception as e:
        try:
            conn = sqlite3.connect(str(db_path), timeout=30)
            c = conn.cursor()
            c.execute("UPDATE overall_progress SET status = 'failed'")
            conn.commit()
            conn.close()
        except Exception:
            pass
        raise e

    summary = {
        "collection": collection_name,
        "discovered": len(files),
        "processed": len(processed_files),
        "skipped": len(skipped_files),
        "failed_files": failed_files,
        "batch_failures": batch_failures,
        "upserted_chunks": total_upserted,
    }
    logger.info(f"Ingestion Summary: {json.dumps(summary)}")
    return summary


def main():
    default_input_dir = str(BACKEND_DIR / "data" / "input_documents")

    parser = argparse.ArgumentParser(
        description="Embed documents from a folder or file list into Qdrant."
    )
    parser.add_argument(
        "--folder",
        "-f",
        default=default_input_dir,
        help="Path to folder containing documents (default: backend/data/input_documents).",
    )
    parser.add_argument(
        "--file",
        nargs="+",
        default=None,
        help="Ingest one or more specific file paths instead of scanning the entire folder.",
    )
    parser.add_argument(
        "--collection", "-c", default=None, help="Qdrant collection name (default: from .env)."
    )
    parser.add_argument(
        "--chunk-size", default=1200, type=int, help="Text chunk size (default: 1200)."
    )
    parser.add_argument(
        "--chunk-overlap", default=150, type=int, help="Text chunk overlap (default: 150)."
    )
    parser.add_argument(
        "--batch-size",
        default=get_env_int("EMBEDDING_BATCH_SIZE", 32),
        type=int,
        help="Chunks per embedding request.",
    )
    parser.add_argument(
        "--workers",
        default=get_env_int("EMBEDDING_CONCURRENCY_WORKERS", 8),
        type=int,
        help="Parallel worker concurrency limit.",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Clear existing Qdrant collection and re-embed all files from scratch.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-ingestion of specified/discovered files even if already indexed.",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Inspect Qdrant collection and last ingestion status without modifying data.",
    )

    args = parser.parse_args()
    if args.status:
        print_status(args.collection)
        return

    embed_and_index_folder(
        folder_path=None if args.file else args.folder,
        file_paths=args.file,
        collection_name=args.collection,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        batch_size=args.batch_size,
        max_workers=args.workers,
        recreate_collection=args.recreate,
        force_reingest=args.force,
    )


if __name__ == "__main__":
    main()
