"""Full request-lifecycle latency tracker for the RAG pipeline.

Records high-resolution timestamps at each pipeline stage and computes
derived latency metrics, token throughput, and a structured diagnostic
JSON log per the specification in
``Latency Instrumentation and User-Perceived Response Timing.pdf``.

Usage::

    tracker = LatencyTracker()
    tracker.mark("request_received")
    # ... pipeline stages ...
    tracker.mark("retrieval_started")
    # etc.
    diagnostics = tracker.compute_metrics(input_tokens=1842, output_tokens=347)
    tracker.emit_diagnostic_log(request_id="resp_abc", logger=logger)
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any


class LatencyTracker:
    """Mutable timing context threaded through a single RAG request.

    All timestamps are recorded via ``time.perf_counter()`` for
    monotonic, high-resolution measurements.  ``compute_metrics()``
    converts deltas to milliseconds and derives throughput rates.
    """

    def __init__(self) -> None:
        self._timestamps: dict[str, float] = {}
        self._metrics: dict[str, float | None] | None = None

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    def mark(self, event_name: str) -> None:
        """Record a timestamp for *event_name* (idempotent — first call wins)."""
        if event_name not in self._timestamps:
            self._timestamps[event_name] = time.perf_counter()

    def mark_override(self, event_name: str) -> None:
        """Record / overwrite a timestamp (useful for the streaming loop)."""
        self._timestamps[event_name] = time.perf_counter()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _delta_ms(self, end: str, start: str) -> float | None:
        """Return ``(end - start)`` in milliseconds, or ``None``."""
        t_end = self._timestamps.get(end)
        t_start = self._timestamps.get(start)
        if t_end is not None and t_start is not None:
            return (t_end - t_start) * 1000.0
        return None

    # ------------------------------------------------------------------
    # Derived Metrics
    # ------------------------------------------------------------------

    def compute_metrics(
        self,
        input_tokens: int = 0,
        output_tokens: int = 0,
    ) -> dict[str, Any]:
        """Compute all derived metrics from recorded timestamps.

        Parameters
        ----------
        input_tokens:
            Number of prompt / input tokens (from LLM usage callback).
        output_tokens:
            Number of completion / output tokens.

        Returns
        -------
        dict
            Mapping of metric name → value (``float | int | None``).
        """
        m: dict[str, Any] = {}

        # --- Latency breakdown -------------------------------------------
        m["rag_latency_ms"] = self._delta_ms("prompt_ready", "request_received")
        m["prompt_construction_latency_ms"] = self._delta_ms(
            "prompt_ready", "prompt_construction_started"
        )
        m["llm_request_latency_ms"] = self._delta_ms(
            "llm_first_token_received", "llm_request_started"
        )
        m["prefill_latency_ms"] = self._delta_ms(
            "llm_first_token_received", "prompt_ready"
        )
        m["first_token_latency_ms"] = self._delta_ms(
            "llm_first_token_received", "request_received"
        )
        m["first_chunk_latency_ms"] = self._delta_ms(
            "first_chunk_sent", "request_received"
        )
        # Server-side approximation (client instrumentation unavailable)
        m["first_visible_content_latency_ms"] = m["first_chunk_latency_ms"]
        m["total_generation_time_ms"] = self._delta_ms(
            "generation_completed", "llm_first_token_received"
        )
        m["total_response_time_ms"] = self._delta_ms(
            "final_response_sent", "request_received"
        )

        # --- Existing metrics preserved ----------------------------------
        m["retrieval_time_ms"] = self._delta_ms(
            "retrieval_completed", "retrieval_started"
        )
        m["context_reranker_time_ms"] = self._delta_ms(
            "reranking_completed", "reranking_started"
        )

        # --- Token counts ------------------------------------------------
        m["input_token_count"] = input_tokens
        m["output_token_count"] = output_tokens
        m["total_token_count"] = input_tokens + output_tokens

        # --- Throughput --------------------------------------------------
        prefill_sec = (m.get("prefill_latency_ms") or 0) / 1000.0
        generation_sec = (m.get("total_generation_time_ms") or 0) / 1000.0
        total_sec = (m.get("total_response_time_ms") or 0) / 1000.0

        m["prompt_tokens_per_second"] = (
            round(input_tokens / prefill_sec, 1) if prefill_sec > 0 else None
        )
        m["generation_tokens_per_second"] = (
            round(output_tokens / generation_sec, 1) if generation_sec > 0 else None
        )
        m["effective_user_tokens_per_second"] = (
            round(output_tokens / total_sec, 1) if total_sec > 0 else None
        )

        self._metrics = m
        return m

    # ------------------------------------------------------------------
    # Diagnostic Logging
    # ------------------------------------------------------------------

    def emit_diagnostic_log(
        self,
        request_id: str,
        logger: logging.Logger,
    ) -> None:
        """Emit a single structured JSON performance record at INFO level."""
        if self._metrics is None:
            return

        record: dict[str, Any] = {"request_id": request_id}
        record.update(self._metrics)

        # Round all float values to 1 decimal place for readability
        for key, val in record.items():
            if isinstance(val, float):
                record[key] = round(val, 1)

        logger.info(
            "📊 LATENCY DIAGNOSTIC: %s",
            json.dumps(record, indent=2),
        )

    # ------------------------------------------------------------------
    # Convenience — raw timestamps for external consumers
    # ------------------------------------------------------------------

    @property
    def timestamps(self) -> dict[str, float]:
        """Return a copy of all recorded timestamps."""
        return dict(self._timestamps)

    @property
    def metrics(self) -> dict[str, Any] | None:
        """Return the last computed metrics dict (or None)."""
        return self._metrics
