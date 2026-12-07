/**
 * =========================================================================
 * ⚖️ ARG Tax & Corporate Law Intelligence - RAG API Client (V2)
 * =========================================================================
 * Integrates with the upgraded multi-stage ReAct RAG backend (/api/v2/query).
 * Supports OpenAI-style multi-turn chat history, calibrated confidence scores,
 * chain-of-thought reasoning, web search telemetry, and workflow traces.
 */

export interface FileAttachment {
  id: string;
  name: string;
  type: "document" | "image" | "text" | "word" | "pdf";
  mime_type: string;
  size: number;
  data_url?: string;     // Full Base64 data URL (e.g. data:application/pdf;base64,...)
  base64?: string;       // Pure Base64 content without data URI prefix
  text_content?: string; // Plain text string if file is readable as text
}

export interface ChatMessage {
  role: "user" | "assistant" | "system";
  content: string;
  attachments?: FileAttachment[];
}

export interface QueryRequest {
  query?: string;                           // Active query string
  messages?: ChatMessage[];                 // Full conversation history
  chat_history?: ChatMessage[];             // Alias format for backward compatibility
  attachments?: FileAttachment[];           // Current turn attachments
  files?: FileAttachment[];                 // Alias format for file attachments
  user_id?: string;                         // Session / user identifier (default: "anonymous")
  session_id?: string;                      // Active session identifier
  conversation_id?: string;                 // Conversation tracking
}

export interface RetrievedChunkMetadata {
  document_type?: string;
  source_file?: string;
  page_number?: number | string;
  title?: string;
  source?: string;
  page?: number | string;
  [key: string]: unknown;
}

export interface RetrievedChunk {
  content: string;
  score: number;                            // Calibrated relevance score (0.0 to 1.0)
  chunk_id?: string;
  metadata?: RetrievedChunkMetadata;
  final_rerank_score?: number;
}

export interface StepWorkflowDetail {
  step_name: string;
  execution_time_ms: number;
  details?: Record<string, unknown>;
}

export interface TokenBreakdown {
  query_expansion_tokens?: Record<string, unknown>;
  retrieval_stage_tokens?: Record<string, unknown>;
  agent_generation_tokens?: Record<string, unknown>;
  total_query_tokens: number;
}

// Type alias for backward compatibility
export type TokenUsage = TokenBreakdown;

export interface AttachmentSummary {
  id?: string;
  name: string;
  type?: string;
  mime_type?: string;
  size?: number;
  page_count?: number;
  is_image: boolean;
  text_length: number;
  error?: string | null;
}

export interface RAGQueryResponse {
  query_id: string;
  original_query: string;
  sanitized_query?: string;
  expanded_keywords?: string[];
  retrieved_chunk_count?: number;
  filtered_chunk_count?: number;
  final_chunk_count?: number;
  retrieved_chunks: RetrievedChunk[];
  web_search_used: boolean;
  final_response: string;                   // Markdown formatted legal analysis
  reasoning_content?: string;               // Chain-of-thought thinking block
  security_warnings?: string[];
  total_execution_time_ms?: number;
  token_usage?: TokenBreakdown;
  workflow_trace?: StepWorkflowDetail[];
  attachments_processed?: AttachmentSummary[];
}

export interface BackendHealthStatus {
  status: "healthy" | "degraded" | "offline";
  details?: string;
  pointsCount?: number;
}

export type QueryResponse = RAGQueryResponse;

export const DEFAULT_BACKEND_URL =
  (import.meta as unknown as { env?: Record<string, string> }).env?.VITE_BACKEND_API_URL ||
  "http://localhost:8000";

/**
 * Sends a query along with the full conversation history and optional file attachments
 * to the /api/v2/query endpoint.
 *
 * @param query The latest user query string
 * @param userId Optional user or session identifier
 * @param backendUrl Base URL of the RAG backend server
 * @param conversationHistory Optional array of prior messages for multi-turn context
 * @param sessionId Optional session identifier for backend session memory
 * @param attachments Optional array of file attachments with base64/data_url payloads
 * @returns Parsed QueryResponse with rich metadata
 */
export async function sendQueryToRAG(
  query: string,
  userId: string = "user_frontend",
  backendUrl: string = DEFAULT_BACKEND_URL,
  conversationHistory?: ChatMessage[],
  sessionId?: string,
  attachments?: FileAttachment[]
): Promise<RAGQueryResponse> {
  const sanitizedBaseUrl = backendUrl.replace(/\/+$/, "");
  const endpoint = `${sanitizedBaseUrl}/api/v2/query`;

  // Construct message array including previous context and current query
  const messagesPayload: ChatMessage[] = [];
  if (conversationHistory && conversationHistory.length > 0) {
    for (const m of conversationHistory) {
      if (m.content && (m.role === "user" || m.role === "assistant" || m.role === "system")) {
        messagesPayload.push({
          role: m.role,
          content: m.content,
          ...(m.attachments && m.attachments.length > 0 ? { attachments: m.attachments } : {}),
        });
      }
    }
  }

  // Ensure current user query is at the tail
  const lastMsg = messagesPayload[messagesPayload.length - 1];
  if (!lastMsg || lastMsg.role !== "user" || lastMsg.content !== query) {
    messagesPayload.push({
      role: "user",
      content: query,
      ...(attachments && attachments.length > 0 ? { attachments } : {}),
    });
  } else if (attachments && attachments.length > 0 && !lastMsg.attachments) {
    lastMsg.attachments = attachments;
  }

  const sid = sessionId || userId;
  const payload: QueryRequest = {
    query: query,
    messages: messagesPayload,
    chat_history: messagesPayload,
    attachments: attachments && attachments.length > 0 ? attachments : undefined,
    files: attachments && attachments.length > 0 ? attachments : undefined,
    user_id: userId,
    session_id: sid,
    conversation_id: sid,
  };

  try {
    const response = await fetch(endpoint, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "application/json",
        "ngrok-skip-browser-warning": "true",
      },
      body: JSON.stringify(payload),
    });

    if (!response.ok) {
      let errorMessage = `HTTP error ${response.status}: ${response.statusText}`;
      try {
        const errorData = (await response.json()) as Record<string, unknown>;
        if (errorData?.detail) {
          errorMessage =
            typeof errorData.detail === "string"
              ? errorData.detail
              : JSON.stringify(errorData.detail);
        } else if (errorData?.message && typeof errorData.message === "string") {
          errorMessage = errorData.message;
        }
      } catch {
        const textError = await response.text();
        if (textError) errorMessage = textError;
      }
      throw new Error(errorMessage);
    }

    const data = (await response.json()) as Record<string, unknown>;

    // Normalize and sanitize response data
    const rawChunks = Array.isArray(data.retrieved_chunks) ? data.retrieved_chunks : [];
    const normalizedChunks: RetrievedChunk[] = rawChunks.map((chunk: unknown) => {
      const c = (chunk && typeof chunk === "object" ? chunk : {}) as Record<string, unknown>;
      const rawScore = typeof c.score === "number" ? c.score : (typeof c.final_rerank_score === "number" ? c.final_rerank_score : 0);
      return {
        content: typeof c.content === "string" ? c.content : "",
        score: rawScore,
        chunk_id: typeof c.chunk_id === "string" ? c.chunk_id : undefined,
        metadata: (c.metadata && typeof c.metadata === "object" ? c.metadata : {}) as RetrievedChunkMetadata,
        final_rerank_score: typeof c.final_rerank_score === "number" ? c.final_rerank_score : undefined,
      };
    });

    const rawSteps = Array.isArray(data.workflow_trace) ? data.workflow_trace : [];
    const normalizedTrace: StepWorkflowDetail[] = rawSteps.map((step: unknown) => {
      const s = (step && typeof step === "object" ? step : {}) as Record<string, unknown>;
      return {
        step_name: typeof s.step_name === "string" ? s.step_name : "Execution Step",
        execution_time_ms: typeof s.execution_time_ms === "number" ? s.execution_time_ms : 0,
        details: (s.details && typeof s.details === "object" ? s.details : {}) as Record<string, unknown>,
      };
    });

    const normalizedResponse: RAGQueryResponse = {
      query_id: typeof data.query_id === "string" ? data.query_id : `qid_${Date.now()}`,
      original_query: typeof data.original_query === "string" ? data.original_query : query,
      sanitized_query: typeof data.sanitized_query === "string" ? data.sanitized_query : query,
      expanded_keywords: Array.isArray(data.expanded_keywords)
        ? (data.expanded_keywords as string[])
        : [],
      retrieved_chunk_count: typeof data.retrieved_chunk_count === "number" ? data.retrieved_chunk_count : 0,
      filtered_chunk_count: typeof data.filtered_chunk_count === "number" ? data.filtered_chunk_count : 0,
      final_chunk_count: typeof data.final_chunk_count === "number" ? data.final_chunk_count : 0,
      retrieved_chunks: normalizedChunks,
      web_search_used: Boolean(data.web_search_used),
      final_response:
        typeof data.final_response === "string"
          ? data.final_response
          : typeof data.answer === "string"
          ? data.answer
          : typeof data.response === "string"
          ? data.response
          : "No response received from RAG engine.",
      reasoning_content: typeof data.reasoning_content === "string" ? data.reasoning_content : undefined,
      security_warnings: Array.isArray(data.security_warnings)
        ? (data.security_warnings as string[])
        : [],
      total_execution_time_ms:
        typeof data.total_execution_time_ms === "number"
          ? data.total_execution_time_ms
          : undefined,
      token_usage: (data.token_usage && typeof data.token_usage === "object"
        ? (data.token_usage as TokenBreakdown)
        : {
            query_expansion_tokens: {},
            retrieval_stage_tokens: {},
            agent_generation_tokens: {},
            total_query_tokens: 0,
          }),
      workflow_trace: normalizedTrace,
      attachments_processed: Array.isArray(data.attachments_processed)
        ? (data.attachments_processed as AttachmentSummary[])
        : [],
    };

    return normalizedResponse;
  } catch (error: unknown) {
    if (error instanceof TypeError && error.message.includes("fetch")) {
      throw new Error(
        `Unable to reach RAG backend at ${endpoint}. Please ensure the server is running (e.g. \`python app.py\`).`,
        { cause: error }
      );
    }
    if (error instanceof Error) {
      throw error;
    }
    throw new Error(String(error), { cause: error });
  }
}

/**
 * Checks /api/v2/health to verify live backend and dependency readiness.
 */
export async function checkBackendHealth(
  backendUrl: string = DEFAULT_BACKEND_URL
): Promise<BackendHealthStatus> {
  const sanitizedBaseUrl = backendUrl.replace(/\/+$/, "");
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 4000);
  try {
    const resp = await fetch(`${sanitizedBaseUrl}/api/v2/health`, {
      method: "GET",
      headers: {
        Accept: "application/json",
        "ngrok-skip-browser-warning": "true",
      },
      signal: controller.signal,
    });
    if (!resp.ok) {
      return { status: "degraded", details: `HTTP ${resp.status}` };
    }
    const data = (await resp.json()) as {
      status?: string;
      services?: {
        qdrant?: { status?: string; points_count?: number };
        postgresql?: { status?: string };
        redis?: { status?: string };
      };
    };
    const qdrant = data.services?.qdrant;
    const pointsCount = typeof qdrant?.points_count === "number" ? qdrant.points_count : 0;
    const status = data.status === "healthy" ? "healthy" : "degraded";
    return {
      status,
      pointsCount,
      details: `Qdrant: ${qdrant?.status || "unknown"} (${pointsCount} chunks), PG: ${data.services?.postgresql?.status || "unknown"}, Redis: ${data.services?.redis?.status || "unknown"}`,
    };
  } catch {
    return { status: "offline", details: `Cannot reach ${sanitizedBaseUrl}` };
  } finally {
    clearTimeout(timer);
  }
}
