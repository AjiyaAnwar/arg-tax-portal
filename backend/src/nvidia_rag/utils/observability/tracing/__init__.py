# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Tracing helpers public API.
"""

from .helpers import (
    create_nv_ingest_trace_context,
    get_current_usage_scope,
    get_tracer,
    process_nv_ingest_traces,
    set_span_llm_usage,
    trace_function,
    traced_span,
    usage_collector_scope,
)


def instrument(*args, **kwargs):
    """Lazily import instrumentation so optional OpenTelemetry extras are only required when tracing is enabled."""
    from .instrumentation import instrument as _instrument

    return _instrument(*args, **kwargs)

__all__ = [
    "create_nv_ingest_trace_context",
    "get_current_usage_scope",
    "get_tracer",
    "instrument",
    "process_nv_ingest_traces",
    "set_span_llm_usage",
    "trace_function",
    "traced_span",
    "usage_collector_scope",
]
