import React, { useState, useEffect, useRef } from "react";
import { v4 as uuidv4 } from "uuid";
import Login, { AUTH_STORAGE_KEY } from "./Login";
import {
  sendQueryToRAG,
  checkBackendHealth,
  DEFAULT_BACKEND_URL,
  type BackendHealthStatus,
  type RAGQueryResponse,
  type RetrievedChunk,
  type RetrievedChunkMetadata,
  type StepWorkflowDetail,
  type TokenUsage,
  type ChatMessage,
  type FileAttachment,
} from "./ragClient";

export interface CustomMessage {
  id: string;
  role: "user" | "assistant" | "system";
  content: string;
  timestamp: number;
  // Rich Metadata
  query_id?: string;
  reasoning_content?: string;
  retrieved_chunks?: RetrievedChunk[];
  expanded_keywords?: string[];
  workflow_trace?: StepWorkflowDetail[];
  token_usage?: TokenUsage;
  total_execution_time_ms?: number;
  web_search_used?: boolean;
  security_warnings?: string[];
  attachments?: FileAttachment[];
}

export interface ChatSession {
  id: string;
  title: string;
  icon: string;
  messages: CustomMessage[];
  createdAt: number;
}

const STORAGE_KEY_PREFIX = "rag_tax_chat_sessions_v2";
const ACTIVE_SESSION_KEY_PREFIX = "rag_tax_active_session_id_v2";
const BACKEND_URL_KEY = "rag_tax_backend_url";
const MAX_ATTACHMENT_BYTES = 15 * 1024 * 1024; // 15 MB per file

function getUserStorageKey(prefix: string, username?: string | null): string {
  const safeUser = (username || "anonymous").trim().toLowerCase();
  return `${prefix}_${safeUser}`;
}

function isSafeExternalUrl(url: string): boolean {
  const trimmed = url.trim();
  if (!trimmed) return false;
  if (trimmed.startsWith("/")) return true;
  try {
    const parsed = new URL(trimmed);
    return parsed.protocol === "http:" || parsed.protocol === "https:" || parsed.protocol === "mailto:";
  } catch {
    return false;
  }
}

function getTimestamp(): number {
  return Date.now();
}

function createUniqueId(prefix: string): string {
  return `${prefix}_${uuidv4()}`;
}

function formatFileSize(bytes?: number): string {
  if (!bytes || bytes <= 0) return "";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function getFileIcon(type?: string): string {
  switch (type) {
    case "image":
      return "🖼️";
    case "pdf":
      return "📕";
    case "word":
      return "📘";
    case "text":
      return "📝";
    default:
      return "📄";
  }
}

async function readFileAsync(file: File): Promise<FileAttachment> {
  const ext = file.name.split(".").pop()?.toLowerCase() || "";
  let fileType: FileAttachment["type"] = "document";
  if (["png", "jpg", "jpeg", "webp", "svg", "gif"].includes(ext)) {
    fileType = "image";
  } else if (["pdf"].includes(ext)) {
    fileType = "pdf";
  } else if (["doc", "docx"].includes(ext)) {
    fileType = "word";
  } else if (["txt", "csv", "md", "json", "xml", "log", "sql"].includes(ext)) {
    fileType = "text";
  }

  const mimeType =
    file.type ||
    (fileType === "pdf"
      ? "application/pdf"
      : fileType === "word"
      ? ext === "docx"
        ? "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        : "application/msword"
      : fileType === "text"
      ? "text/plain"
      : fileType === "image"
      ? `image/${ext === "jpg" ? "jpeg" : ext}`
      : "application/octet-stream");

  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(reader.error || new Error(`Failed to read file: ${file.name}`));
    reader.onload = async () => {
      try {
        const dataUrl = reader.result as string;
        const base64Index = dataUrl.indexOf(";base64,");
        const base64 = base64Index !== -1 ? dataUrl.substring(base64Index + 8) : "";

        let textContent: string | undefined = undefined;
        if (fileType === "text") {
          try {
            textContent = await file.text();
          } catch {
            // Text decoding fallback ignored
          }
        }

        resolve({
          id: createUniqueId("file"),
          name: file.name,
          type: fileType,
          mime_type: mimeType,
          size: file.size,
          data_url: dataUrl,
          base64: base64,
          text_content: textContent,
        });
      } catch (err) {
        reject(err);
      }
    };

    reader.readAsDataURL(file);
  });
}

export default function App() {
  const [currentUser, setCurrentUser] = useState<{ username: string; email: string; role: string } | null>(() => {
    try {
      const saved = localStorage.getItem(AUTH_STORAGE_KEY) || sessionStorage.getItem(AUTH_STORAGE_KEY);
      return saved ? JSON.parse(saved) : null;
    } catch {
      return null;
    }
  });

  const handleLogout = () => {
    localStorage.removeItem(AUTH_STORAGE_KEY);
    sessionStorage.removeItem(AUTH_STORAGE_KEY);
    setCurrentUser(null);
    setSessions([]);
    setActiveSessionId(null);
    setMessages([]);
  };

  const handleLoginSuccess = (user: { username: string; email: string; role: string }) => {
    setCurrentUser(user);
    try {
      const storageKey = getUserStorageKey(STORAGE_KEY_PREFIX, user.username);
      const activeKey = getUserStorageKey(ACTIVE_SESSION_KEY_PREFIX, user.username);
      const savedSessions = localStorage.getItem(storageKey);
      const loaded: ChatSession[] = savedSessions ? JSON.parse(savedSessions) : [];
      setSessions(loaded);
      const savedActiveId = localStorage.getItem(activeKey);
      if (savedActiveId && loaded.some((s) => s.id === savedActiveId)) {
        setActiveSessionId(savedActiveId);
        const active = loaded.find((s) => s.id === savedActiveId);
        setMessages(active?.messages || []);
      } else {
        setActiveSessionId(null);
        setMessages([]);
      }
    } catch {
      setSessions([]);
      setMessages([]);
    }
  };

  const userStorageKey = getUserStorageKey(STORAGE_KEY_PREFIX, currentUser?.username);
  const userActiveSessionKey = getUserStorageKey(ACTIVE_SESSION_KEY_PREFIX, currentUser?.username);

  const [sessions, setSessions] = useState<ChatSession[]>(() => {
    try {
      const initialKey = getUserStorageKey(STORAGE_KEY_PREFIX, currentUser?.username);
      const saved = localStorage.getItem(initialKey) || localStorage.getItem(STORAGE_KEY_PREFIX);
      return saved ? JSON.parse(saved) : [];
    } catch {
      return [];
    }
  });

  const [activeSessionId, setActiveSessionId] = useState<string | null>(() => {
    try {
      const initialKey = getUserStorageKey(STORAGE_KEY_PREFIX, currentUser?.username);
      const initialActiveKey = getUserStorageKey(ACTIVE_SESSION_KEY_PREFIX, currentUser?.username);
      const savedActiveId = localStorage.getItem(initialActiveKey);
      const savedSessions = localStorage.getItem(initialKey);
      const loadedSessions: ChatSession[] = savedSessions ? JSON.parse(savedSessions) : [];
      if (savedActiveId && loadedSessions.some((s) => s.id === savedActiveId)) {
        return savedActiveId;
      }
    } catch {
      // ignore error
    }
    return null;
  });

  const [messages, setMessages] = useState<CustomMessage[]>(() => {
    try {
      const initialKey = getUserStorageKey(STORAGE_KEY_PREFIX, currentUser?.username);
      const initialActiveKey = getUserStorageKey(ACTIVE_SESSION_KEY_PREFIX, currentUser?.username);
      const savedActiveId = localStorage.getItem(initialActiveKey);
      const savedSessions = localStorage.getItem(initialKey);
      const loadedSessions: ChatSession[] = savedSessions ? JSON.parse(savedSessions) : [];
      if (savedActiveId) {
        const active = loadedSessions.find((s) => s.id === savedActiveId);
        if (active) return active.messages || [];
      }
    } catch {
      // ignore error
    }
    return [];
  });

  const [inputValue, setInputValue] = useState("");
  const [isGenerating, setIsGenerating] = useState(false);
  const [errorMessage, setErrorMessage] = useState("");
  const [backendUrl, setBackendUrl] = useState<string>(() => {
    return localStorage.getItem(BACKEND_URL_KEY) || DEFAULT_BACKEND_URL;
  });
  const [backendHealth, setBackendHealth] = useState<BackendHealthStatus>({
    status: "degraded",
    details: "Checking backend connection...",
  });
  const [showConfigModal, setShowConfigModal] = useState(false);
  const [customBackendInput, setCustomBackendInput] = useState(backendUrl);

  // Expanded card toggle states
  const [expandedReasoning, setExpandedReasoning] = useState<Record<string, boolean>>({});
  const [expandedSources, setExpandedSources] = useState<Record<string, boolean>>({});
  const [expandedTrace, setExpandedTrace] = useState<Record<string, boolean>>({});
  const [copiedMsgId, setCopiedMsgId] = useState<string | null>(null);

  // File attachments state (client preview & base64 payload)
  const [attachedFiles, setAttachedFiles] = useState<FileAttachment[]>([]);
  const [isReadingAttachments, setIsReadingAttachments] = useState<boolean>(false);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  const messagesEndRef = useRef<HTMLDivElement>(null);
  const scrollContainerRef = useRef<HTMLDivElement>(null);

  // Check backend health when backendUrl changes
  useEffect(() => {
    let cancelled = false;
    checkBackendHealth(backendUrl).then((res) => {
      if (!cancelled) setBackendHealth(res);
    });
    return () => {
      cancelled = true;
    };
  }, [backendUrl]);

  const changeActiveSessionId = (id: string | null) => {
    setActiveSessionId(id);
    if (id) {
      localStorage.setItem(userActiveSessionKey, id);
    } else {
      localStorage.removeItem(userActiveSessionKey);
    }
  };

  // Save session state helper
  const persistSessions = (updatedSessions: ChatSession[]) => {
    setSessions(updatedSessions);
    try {
      localStorage.setItem(userStorageKey, JSON.stringify(updatedSessions));
    } catch (e) {
      console.error("Failed to persist sessions:", e);
    }
  };

  // Auto scroll to bottom on new messages
  useEffect(() => {
    if (scrollContainerRef.current) {
      scrollContainerRef.current.scrollTo({
        top: scrollContainerRef.current.scrollHeight,
        behavior: "smooth",
      });
    }
  }, [messages, isGenerating]);

  // Toggle reasoning accordion
  const toggleReasoning = (messageId: string) => {
    setExpandedReasoning((prev) => ({
      ...prev,
      [messageId]: !prev[messageId],
    }));
  };

  // Toggle sources drawer
  const toggleSources = (messageId: string) => {
    setExpandedSources((prev) => ({
      ...prev,
      [messageId]: !prev[messageId],
    }));
  };

  // Toggle workflow trace
  const toggleTrace = (messageId: string) => {
    setExpandedTrace((prev) => ({
      ...prev,
      [messageId]: !prev[messageId],
    }));
  };

  // Copy assistant response
  const handleCopyMessage = (text: string, messageId: string) => {
    navigator.clipboard.writeText(text);
    setCopiedMsgId(messageId);
    setTimeout(() => setCopiedMsgId(null), 2000);
  };

  // Copy chunk excerpt
  const handleCopyChunk = (content: string, btnId: string) => {
    navigator.clipboard.writeText(content);
    const btn = document.getElementById(btnId);
    if (btn) {
      const originalText = btn.innerText;
      btn.innerText = "Copied!";
      setTimeout(() => {
        btn.innerText = originalText;
      }, 1500);
    }
  };

  // Start fresh chat
  const startNewChat = () => {
    changeActiveSessionId(null);
    setMessages([]);
    setErrorMessage("");
    setAttachedFiles([]);
    setIsGenerating(false);
  };

  // Switch session
  const selectSession = (sessionId: string) => {
    const session = sessions.find((s) => s.id === sessionId);
    if (session) {
      changeActiveSessionId(sessionId);
      const sessionMsgs = session.messages || [];
      setMessages(sessionMsgs);
      setErrorMessage("");
      setAttachedFiles([]);
    }
  };

  // Delete session
  const deleteSession = (e: React.MouseEvent, sessionId: string) => {
    e.stopPropagation();
    const updated = sessions.filter((s) => s.id !== sessionId);
    persistSessions(updated);

    if (activeSessionId === sessionId) {
      startNewChat();
    }
  };

  // File upload preview handling with browser FileReader & size validation
  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files;
    if (!files || files.length === 0) return;

    setErrorMessage("");
    const fileList = Array.from(files);
    const oversized = fileList.filter((f) => f.size > MAX_ATTACHMENT_BYTES);
    if (oversized.length > 0) {
      setErrorMessage(
        `File(s) exceed the 15 MB limit: ${oversized.map((f) => f.name).join(", ")}.`
      );
    }
    const validFiles = fileList.filter((f) => f.size <= MAX_ATTACHMENT_BYTES);
    if (validFiles.length === 0) {
      if (fileInputRef.current) fileInputRef.current.value = "";
      return;
    }

    setIsReadingAttachments(true);
    try {
      const readResults = await Promise.all(validFiles.map((f) => readFileAsync(f)));
      setAttachedFiles((prev) => [...prev, ...readResults]);
    } catch (err) {
      console.error("Failed to read attached files:", err);
      setErrorMessage("Failed to read attached file(s). Please try again.");
    } finally {
      setIsReadingAttachments(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  };

  const removeAttachedFile = (id: string) => {
    setAttachedFiles((prev) => prev.filter((f) => f.id !== id));
  };

  // Save custom backend URL & verify health
  const saveBackendUrl = () => {
    const raw = customBackendInput.trim() || DEFAULT_BACKEND_URL;
    if (!/^https?:\/\/.+/i.test(raw)) {
      setErrorMessage("Backend URL must start with http:// or https://");
      return;
    }
    const cleanUrl = raw.replace(/\/+$/, "");
    setBackendUrl(cleanUrl);
    setCustomBackendInput(cleanUrl);
    localStorage.setItem(BACKEND_URL_KEY, cleanUrl);
    setShowConfigModal(false);
    checkBackendHealth(cleanUrl).then(setBackendHealth);
  };

  // Format filename cleanly
  const formatSourceTitle = (sourceMetadata?: RetrievedChunkMetadata, index?: number): string => {
    if (!sourceMetadata) return `Legal Authority #${(index || 0) + 1}`;
    if (sourceMetadata.title) return String(sourceMetadata.title);
    if (sourceMetadata.source_file) {
      const clean = String(sourceMetadata.source_file).split("/").pop()?.split("\\").pop() || "";
      return clean.replace(/_/g, " ");
    }
    if (sourceMetadata.source) {
      const clean = String(sourceMetadata.source).split("/").pop()?.split("\\").pop() || "";
      return clean.replace(/_/g, " ");
    }
    return `Statutory Source #${(index || 0) + 1}`;
  };

  // Handle Query Submission to Multi-Turn Backend (/api/v2/query)
  const handleSend = async (queryText: string) => {
    const trimmedQuery = queryText.trim();
    if (!trimmedQuery && attachedFiles.length === 0) return;
    if (isGenerating) return;

    setErrorMessage("");
    setIsGenerating(true);

    const userAttachments = [...attachedFiles];
    setAttachedFiles([]);
    setInputValue("");
    if (textareaRef.current) {
      textareaRef.current.style.height = "auto";
    }

    const currentTimestamp = getTimestamp();
    const userMessage: CustomMessage = {
      id: createUniqueId("msg_user"),
      role: "user",
      content:
        trimmedQuery ||
        `[Attached Documents: ${userAttachments.map((f) => f.name).join(", ")}]`,
      timestamp: currentTimestamp,
      attachments: userAttachments,
    };

    // Grab previous messages from state to ensure complete history across multiple turns
    const currentSessionMessages = [...messages, userMessage];

    let currentSessionId = activeSessionId;
    const cleanTitle =
      trimmedQuery.length > 32
        ? trimmedQuery.substring(0, 32) + "..."
        : trimmedQuery || "Tax Advisory Session";

    // If new session, assign a new ID
    if (!currentSessionId) {
      currentSessionId = createUniqueId("session");
      changeActiveSessionId(currentSessionId);
    }

    // Update UI messages immediately
    setMessages(currentSessionMessages);

    // Persist user message to sessions immediately
    const sid = currentSessionId;
    setSessions((prev) => {
      const existingIdx = prev.findIndex((s) => s.id === sid);
      let updated: ChatSession[];
      if (existingIdx >= 0) {
        updated = prev.map((s, idx) =>
          idx === existingIdx ? { ...s, messages: currentSessionMessages } : s
        );
      } else {
        const newSession: ChatSession = {
          id: sid,
          title: cleanTitle,
          icon: "⚖️",
          messages: currentSessionMessages,
          createdAt: currentTimestamp,
        };
        updated = [newSession, ...prev];
      }
      try {
        localStorage.setItem(userStorageKey, JSON.stringify(updated));
      } catch (e) {
        console.error("Failed to persist session:", e);
      }
      return updated;
    });

    try {
      // Build full conversation history (all previous turns + current user message)
      const conversationHistory: ChatMessage[] = currentSessionMessages.map((m) => ({
        role: m.role,
        content: m.content,
        attachments: m.attachments,
      }));

      // Send multi-turn request to /api/v2/query with session_id & attachments payload
      const response: RAGQueryResponse = await sendQueryToRAG(
        trimmedQuery,
        currentUser?.username || "user_frontend",
        backendUrl,
        conversationHistory,
        sid,
        userAttachments
      );

      const assistantMessage: CustomMessage = {
        id: createUniqueId("msg_asst"),
        role: "assistant",
        content: response.final_response || "No response received from RAG backend.",
        timestamp: getTimestamp(),
        query_id: response.query_id,
        reasoning_content: response.reasoning_content,
        retrieved_chunks: response.retrieved_chunks,
        expanded_keywords: response.expanded_keywords,
        workflow_trace: response.workflow_trace,
        token_usage: response.token_usage,
        total_execution_time_ms: response.total_execution_time_ms,
        web_search_used: response.web_search_used,
        security_warnings: response.security_warnings,
      };

      // Auto-open sources drawer if citations returned
      if (response.retrieved_chunks && response.retrieved_chunks.length > 0) {
        setExpandedSources((prev) => ({
          ...prev,
          [assistantMessage.id]: true,
        }));
      }

      const finalizedMessages = [...currentSessionMessages, assistantMessage];
      setMessages(finalizedMessages);

      // Update sessions state & storage with assistant response
      setSessions((prev) => {
        const existingIdx = prev.findIndex((s) => s.id === sid);
        let updated: ChatSession[];
        if (existingIdx >= 0) {
          updated = prev.map((s, idx) =>
            idx === existingIdx ? { ...s, messages: finalizedMessages } : s
          );
        } else {
          const newSession: ChatSession = {
            id: sid,
            title: cleanTitle,
            icon: "⚖️",
            messages: finalizedMessages,
            createdAt: currentTimestamp,
          };
          updated = [newSession, ...prev];
        }
        try {
          localStorage.setItem(userStorageKey, JSON.stringify(updated));
        } catch (e) {
          console.error("Failed to persist session:", e);
        }
        return updated;
      });
    } catch (err: unknown) {
      console.error("RAG Query Failed:", err);
      const errorMsg =
        (err instanceof Error ? err.message : null) ||
        "Failed to communicate with RAG Backend (/api/v2/query).";
      setErrorMessage(errorMsg);
      checkBackendHealth(backendUrl).then(setBackendHealth);

      // Save error message in chat history
      const errorAssistantMsg: CustomMessage = {
        id: createUniqueId("msg_err"),
        role: "assistant",
        content: `⚠️ **Unable to get response from RAG Backend**\n\n${errorMsg}\n\n*Please verify your backend server is running at \`${backendUrl}\`.*`,
        timestamp: getTimestamp(),
      };

      const finalMessagesWithError = [...currentSessionMessages, errorAssistantMsg];
      setMessages(finalMessagesWithError);

      setSessions((prev) => {
        const existingIdx = prev.findIndex((s) => s.id === sid);
        let updated: ChatSession[];
        if (existingIdx >= 0) {
          updated = prev.map((s, idx) =>
            idx === existingIdx ? { ...s, messages: finalMessagesWithError } : s
          );
        } else {
          const newSession: ChatSession = {
            id: sid,
            title: cleanTitle,
            icon: "⚖️",
            messages: finalMessagesWithError,
            createdAt: currentTimestamp,
          };
          updated = [newSession, ...prev];
        }
        try {
          localStorage.setItem(userStorageKey, JSON.stringify(updated));
        } catch (e) {
          console.error("Failed to persist session:", e);
        }
        return updated;
      });
    } finally {
      setIsGenerating(false);
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSend(inputValue);
    }
  };

  // Convert complex content to string
  const getMessageText = (content: unknown): string => {
    if (!content) return "";
    if (typeof content === "string") return content;
    if (Array.isArray(content)) {
      return content
        .map((part) => {
          if (typeof part === "string") return part;
          if (part && typeof part === "object" && "type" in part && part.type === "text" && "text" in part) {
            return String(part.text || "");
          }
          return "";
        })
        .join("");
    }
    return "";
  };

  // Copy code handler
  const handleCopyCode = (codeText: string, elementId: string) => {
    navigator.clipboard.writeText(codeText);
    const btn = document.getElementById(elementId);
    if (btn) {
      btn.innerText = "Copied!";
      setTimeout(() => {
        btn.innerText = "Copy Code";
      }, 1500);
    }
  };

  // Rich Markdown Formatter (Headers, Tables, Lists, Code, Blockquotes)
  const formatMessageText = (text: string, messageId: string) => {
    if (!text) return "";

    const parts = text.split(/(```[\s\S]*?```)/g);

    return parts.map((part, index) => {
      if (part.startsWith("```") && part.endsWith("```")) {
        const lines = part.slice(3, -3).trim().split("\n");
        let language = "code";
        let codeContent = lines.join("\n");

        if (
          lines[0] &&
          lines[0].length < 20 &&
          !lines[0].includes(" ") &&
          !lines[0].includes("(") &&
          !lines[0].includes("=")
        ) {
          language = lines[0];
          codeContent = lines.slice(1).join("\n");
        }

        const buttonId = `copy_btn_${messageId}_${index}`;

        return (
          <div className="code-block" key={index}>
            <div className="code-block-header">
              <span>{language}</span>
              <button
                id={buttonId}
                onClick={() => handleCopyCode(codeContent, buttonId)}
                className="code-block-copy-btn"
              >
                Copy Code
              </button>
            </div>
            <pre className="code-block-body">
              <code>{codeContent}</code>
            </pre>
          </div>
        );
      }

      const lines = part.split("\n");
      const elements: React.ReactNode[] = [];

      let currentTableHeaders: string[] = [];
      let currentTableRows: string[][] = [];
      let isInTable = false;
      let isHeaderSeparatorNext = false;

      let currentListType: "ul" | "ol" | null = null;
      let currentListItems: React.ReactNode[] = [];

      const flushTable = (key: string) => {
        if (!isInTable) return;

        elements.push(
          <div className="table-responsive" key={`table-container-${key}`}>
            <table className="audit-checklist-table">
              <thead>
                <tr>
                  {currentTableHeaders.map((hdr, hIdx) => (
                    <th key={`th-${hIdx}`}>{formatInlineStyles(hdr)}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {currentTableRows.map((row, rIdx) => (
                  <tr key={`tr-${rIdx}`}>
                    {row.map((cell, cIdx) => (
                      <td key={`td-${cIdx}`}>{formatInlineStyles(cell)}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        );

        currentTableHeaders = [];
        currentTableRows = [];
        isInTable = false;
        isHeaderSeparatorNext = false;
      };

      const flushList = (key: string) => {
        if (!currentListType) return;
        if (currentListType === "ul") {
          elements.push(
            <ul key={`ul-${key}`} className="markdown-list ul-list">
              {currentListItems}
            </ul>
          );
        } else {
          elements.push(
            <ol key={`ol-${key}`} className="markdown-list ol-list">
              {currentListItems}
            </ol>
          );
        }
        currentListItems = [];
        currentListType = null;
      };

      for (let i = 0; i < lines.length; i++) {
        const line = lines[i];
        const trimmed = line.trim();
        const lineKey = `${index}-${i}`;

        if (trimmed.startsWith("|")) {
          flushList(lineKey);
          const cols = trimmed
            .split("|")
            .map((c) => c.trim())
            .filter((_, idx, arr) => idx > 0 && idx < arr.length - 1);

          if (!isInTable) {
            isInTable = true;
            currentTableHeaders = cols;
            isHeaderSeparatorNext = true;
          } else if (isHeaderSeparatorNext) {
            const isSeparator = cols.every(
              (c) => c.replace(/[:-]/g, "").trim() === ""
            );
            if (isSeparator) {
              isHeaderSeparatorNext = false;
            } else {
              currentTableRows.push(cols);
            }
          } else {
            currentTableRows.push(cols);
          }
          continue;
        } else {
          if (isInTable) flushTable(lineKey);
        }

        if (trimmed.startsWith("- ") || trimmed.startsWith("* ")) {
          const bulletText = trimmed.substring(2);
          if (currentListType !== "ul") {
            flushList(lineKey);
            currentListType = "ul";
          }
          currentListItems.push(
            <li key={`li-${lineKey}`}>{formatInlineStyles(bulletText)}</li>
          );
          continue;
        } else if (/^\d+\.\s/.test(trimmed)) {
          const numText = trimmed.replace(/^\d+\.\s/, "");
          if (currentListType !== "ol") {
            flushList(lineKey);
            currentListType = "ol";
          }
          currentListItems.push(
            <li key={`li-${lineKey}`}>{formatInlineStyles(numText)}</li>
          );
          continue;
        } else {
          if (currentListType) flushList(lineKey);
        }

        if (trimmed.startsWith("#")) {
          const hashMatch = trimmed.match(/^(#+)\s*(.*)$/);
          if (hashMatch) {
            const depth = hashMatch[1].length;
            const headerText = hashMatch[2];

            if (depth === 1) {
              elements.push(
                <h1 key={`h1-${lineKey}`} className="markdown-h1">
                  {formatInlineStyles(headerText)}
                </h1>
              );
            } else if (depth === 2) {
              const isExecSummary =
                headerText.toLowerCase().includes("executive summary") ||
                headerText.toLowerCase().includes("key findings");
              elements.push(
                <h2
                  key={`h2-${lineKey}`}
                  className={`markdown-h2 ${isExecSummary ? "exec-summary-h2" : ""}`}
                >
                  {formatInlineStyles(headerText)}
                </h2>
              );
            } else {
              elements.push(
                <h3 key={`h3-${lineKey}`} className="markdown-h3">
                  {formatInlineStyles(headerText)}
                </h3>
              );
            }
            continue;
          }
        }

        if (trimmed.startsWith(">")) {
          const quoteText = trimmed.replace(/^>\s*/, "");
          elements.push(
            <blockquote key={`quote-${lineKey}`} className="markdown-blockquote">
              {formatInlineStyles(quoteText)}
            </blockquote>
          );
          continue;
        }

        if (trimmed) {
          elements.push(
            <p key={`p-${lineKey}`} className="markdown-p">
              {formatInlineStyles(line)}
            </p>
          );
        }
      }

      if (isInTable) flushTable(`end-${index}`);
      if (currentListType) flushList(`end-${index}`);

      return elements;
    });
  };

  // Inline formatting helper
  const formatInlineStyles = (line: string) => {
    if (!line) return "";

    const linkRegex = /(\[.*?\]\(.*?\))/g;
    const parts = line.split(linkRegex);

    return parts.map((part, index) => {
      if (part.startsWith("[") && part.includes("](")) {
        const match = part.match(/\[(.*?)\]\((.*?)\)/);
        if (match) {
          const linkText = match[1];
          const linkUrl = match[2];
          if (isSafeExternalUrl(linkUrl)) {
            return (
              <a
                key={`link-${index}`}
                href={linkUrl}
                target="_blank"
                rel="noopener noreferrer"
                className="markdown-link"
              >
                {linkText}
              </a>
            );
          }
          return `${linkText} (${linkUrl})`;
        }
      }

      const regex = /(\*\*.*?\*\*|`.*?`)/g;
      const tokens = part.split(regex);

      return tokens.map((token, subIndex) => {
        if (token.startsWith("**") && token.endsWith("**")) {
          return (
            <strong key={`bold-${index}-${subIndex}`} className="markdown-bold">
              {token.slice(2, -2)}
            </strong>
          );
        }
        if (token.startsWith("`") && token.endsWith("`")) {
          return (
            <code key={`code-${index}-${subIndex}`} className="markdown-inline-code">
              {token.slice(1, -1)}
            </code>
          );
        }
        return token;
      });
    });
  };

  // Helper to get color classes for calibrated confidence scores (0.0 to 1.0)
  const getScoreBadgeProps = (rawScore: number | undefined) => {
    if (rawScore === undefined || rawScore === null) {
      return { label: "Referenced", className: "score-badge-neutral" };
    }
    // Normalize if score is already 0-100 or 0.0-1.0
    const normalized = rawScore > 1.0 ? rawScore / 100 : rawScore;
    const pct = Math.round(normalized * 100);

    if (normalized >= 0.8) {
      return { label: `${pct}% Match`, className: "score-badge-high" };
    } else if (normalized >= 0.65) {
      return { label: `${pct}% Match`, className: "score-badge-medium" };
    } else {
      return { label: `${pct}% Match`, className: "score-badge-low" };
    }
  };

  if (!currentUser) {
    return <Login onLoginSuccess={handleLoginSuccess} />;
  }

  return (
    <div className="app-container">
      {/* Sidebar Panel */}
      <aside className="sidebar">
        <div className="brand-section">
          <img
            src="/arg-logo-white.svg"
            className="brand-logo-img"
            alt="ARG Logo"
            onError={(e) => {
              (e.currentTarget as HTMLElement).style.display = "none";
            }}
          />
          <div className="brand-title">
            <h1>ARG Tax Portal</h1>
            <span>Legal & Tax Intelligence</span>
          </div>
        </div>

        <button className="new-chat-button" onClick={startNewChat}>
          <span>✨ New Advisory</span>
          <span className="new-chat-icon">+</span>
        </button>

        <nav className="sidebar-nav">
          <div className="sidebar-nav-header">Advisory History</div>
          {sessions.length === 0 ? (
            <div className="sidebar-nav-empty">No previous advisories</div>
          ) : (
            sessions.map((session) => (
              <div
                key={session.id}
                className={`session-item ${
                  session.id === activeSessionId ? "active" : ""
                }`}
                onClick={() => selectSession(session.id)}
              >
                <div className="session-item-content">
                  <span className="session-icon">{session.icon}</span>
                  <span className="session-title">{session.title}</span>
                </div>

                <button
                  onClick={(e) => deleteSession(e, session.id)}
                  className="session-delete-btn"
                  title="Delete advisory"
                >
                  ✕
                </button>
              </div>
            ))
          )}
        </nav>

        <div className="sidebar-footer">
          {currentUser && (
            <div className="sidebar-user-profile">
              <div className="user-profile-left">
                <div className="user-avatar-badge">
                  {(currentUser.username || "A").charAt(0).toUpperCase()}
                </div>
                <div className="user-profile-meta">
                  <span className="user-profile-name">{currentUser.role || "Administrator"}</span>
                  <span className="user-profile-email">{currentUser.email || "admin@argtax.com"}</span>
                </div>
              </div>
              <button
                className="sidebar-logout-btn"
                onClick={handleLogout}
                title="Sign out of portal"
              >
                <span>🚪</span>
                <span>Logout</span>
              </button>
            </div>
          )}

          <div
            className="connection-status"
            onClick={() => {
              setCustomBackendInput(backendUrl);
              setShowConfigModal(true);
            }}
            title={backendHealth.details || "Configure Backend API URL"}
          >
            <span
              className={`status-dot ${
                isGenerating
                  ? "loading"
                  : backendHealth.status === "offline"
                  ? "offline"
                  : backendHealth.status === "degraded"
                  ? "degraded"
                  : ""
              }`}
            ></span>
            <div className="connection-info">
              <span className="connection-title">
                {isGenerating
                  ? "Analyzing Query..."
                  : backendHealth.status === "healthy"
                  ? "Backend Connected"
                  : backendHealth.status === "offline"
                  ? "Backend Offline"
                  : "Backend Degraded"}
              </span>
              <span className="connection-url">{backendUrl}</span>
            </div>
            <span className="connection-gear" aria-label="Backend Settings">
              ⚙️
            </span>
          </div>
        </div>
      </aside>

      {/* Main Chat Interface */}
      <main className="chat-window">
        <header className="chat-header">
          <div className="chat-header-info">
            <h2>ARG Tax & Corporate Law Intelligence</h2>
            <p>Statutory Advisory & Regulatory Compliance</p>
          </div>
          <div className="header-badges">
            <span className="badge">FBR & SECP Jurisprudence</span>
          </div>
        </header>

        {/* Messages List or Welcome Screen */}
        {messages.length === 0 ? (
          <div className="welcome-container">
            <div className="welcome-screen">
              <div className="welcome-logo-wrap">
                <img
                  src="/arg-logo.svg"
                  className="welcome-logo-svg"
                  alt="ARG Corporate Logo"
                />
              </div>
              <h3>ARG Tax Intelligence Engine</h3>
              <p>
                Instant statutory advisory, corporate filings guidance, and regulatory compliance support.
              </p>

              <div className="suggestions-grid">
                <div
                  className="suggestion-card"
                  onClick={() =>
                    handleSend(
                      "What is NTN in Pakistan and who is legally required to obtain it under the Income Tax Ordinance 2001?"
                    )
                  }
                >
                  <h4>📜 Section NTN & Registration Rules</h4>
                  <p>
                    Deconstruct National Tax Number prerequisites, active taxpayer status, and filing duties.
                  </p>
                </div>

                <div
                  className="suggestion-card"
                  onClick={() =>
                    handleSend(
                      "Explain Section 177 special tax audit selection rules and notice compliance timelines under Income Tax Ordinance 2001."
                    )
                  }
                >
                  <h4>📋 Section 177 Tax Audit Rules</h4>
                  <p>
                    Deconstruct audit notice powers, officer statutory deadlines, and taxpayer defense rights.
                  </p>
                </div>

                <div
                  className="suggestion-card"
                  onClick={() =>
                    handleSend(
                      "What are the mandatory SECP compliance filing requirements and Form 29 penalties for private limited companies?"
                    )
                  }
                >
                  <h4>🏢 SECP Corporate Filings</h4>
                  <p>
                    Verify annual statutory returns, director changes, and late filing penalty waivers.
                  </p>
                </div>

                <div
                  className="suggestion-card"
                  onClick={() =>
                    handleSend(
                      "What are the tax rules for gifts between relatives under Section 39 vs cash transactions?"
                    )
                  }
                >
                  <h4>🎁 Gifts & Section 39 Taxability</h4>
                  <p>
                    Analyze banking channel exemptions, relative definitions, and deemed income rules.
                  </p>
                </div>
              </div>
            </div>
          </div>
        ) : (
          <section className="messages-list" ref={scrollContainerRef}>
            <div className="messages-inner-container">
              {messages.map((msg) => {
                if (msg.role !== "user" && msg.role !== "assistant") return null;

                const isUser = msg.role === "user";
                const isReasoningOpen = !!expandedReasoning[msg.id];
                const isSourcesOpen = !!expandedSources[msg.id];
                const isTraceOpen = !!expandedTrace[msg.id];

                const formatTime = (ts?: number) => {
                  if (!ts) return "";
                  try {
                    return new Date(ts).toLocaleTimeString([], {
                      hour: "2-digit",
                      minute: "2-digit",
                    });
                  } catch {
                    return "";
                  }
                };

                if (isUser) {
                  return (
                    <div key={msg.id} className="message-row user">
                      <div className="message-content-wrap user-wrap">
                        <div className="message-bubble user-bubble">
                          {/* Attached File Chips Inside User Message */}
                          {msg.attachments && msg.attachments.length > 0 && (
                            <div className="message-attachments user-attachments">
                              {msg.attachments.map((att) => (
                                <div
                                  key={att.id}
                                  className="user-attachment-chip"
                                  title={`${att.name}${att.size ? ` (${formatFileSize(att.size)})` : ""}`}
                                >
                                  {att.type === "image" && att.data_url ? (
                                    <img
                                      src={att.data_url}
                                      alt={att.name}
                                      className="user-attachment-thumb"
                                      onClick={() => {
                                        if (!att.data_url || !att.data_url.startsWith("data:image/")) return;
                                        const win = window.open("", "_blank", "noopener,noreferrer");
                                        if (win) {
                                          const imgEl = win.document.createElement("img");
                                          imgEl.src = att.data_url;
                                          imgEl.alt = att.name;
                                          imgEl.style.maxWidth = "100%";
                                          imgEl.style.height = "auto";
                                          win.document.body.appendChild(imgEl);
                                        }
                                      }}
                                    />
                                  ) : (
                                    <span className="attachment-icon">{getFileIcon(att.type)}</span>
                                  )}
                                  <div className="user-attachment-info">
                                    <span className="attachment-name">{att.name}</span>
                                    {att.size && (
                                      <span className="attachment-size">
                                        {formatFileSize(att.size)}
                                      </span>
                                    )}
                                  </div>
                                </div>
                              ))}
                            </div>
                          )}

                          <div className="user-message-text">
                            {getMessageText(msg.content)}
                          </div>

                          {msg.timestamp && (
                            <div className="user-message-time">
                              {formatTime(msg.timestamp)}
                            </div>
                          )}
                        </div>

                        <div className="message-avatar-wrap user-avatar" title="You">
                          <svg
                            width="16"
                            height="16"
                            viewBox="0 0 24 24"
                            fill="none"
                            stroke="currentColor"
                            strokeWidth="2.2"
                            strokeLinecap="round"
                            strokeLinejoin="round"
                          >
                            <path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2" />
                            <circle cx="12" cy="7" r="4" />
                          </svg>
                        </div>
                      </div>
                    </div>
                  );
                }

                // AI / Assistant Message (Left-aligned)
                return (
                  <div key={msg.id} className="message-row assistant">
                    <div className="message-content-wrap assistant-wrap">
                      <div
                        className="message-avatar-wrap assistant-avatar"
                        title="ARG Tax & Legal AI"
                      >
                        <span>⚖️</span>
                      </div>

                      <div className="message-bubble assistant-card">
                        {/* Assistant Card Header */}
                        <div className="assistant-card-header">
                          <div className="assistant-badge-info">
                            <span className="assistant-name">ARG Tax & Corporate AI</span>
                            <span className="assistant-tag">Statutory Analysis</span>
                            {msg.web_search_used && (
                              <span className="assistant-tag web-tag" title="Verified with real-time web telemetry">
                                🌐 Live Search
                              </span>
                            )}
                          </div>
                          {msg.timestamp && (
                            <span className="assistant-message-time">
                              {formatTime(msg.timestamp)}
                            </span>
                          )}
                        </div>

                        {/* 1. Expanded Keywords Chips (Option A Feature) */}
                        {msg.expanded_keywords &&
                          msg.expanded_keywords.length > 0 && (
                            <div className="rag-keywords-container">
                              <span className="rag-keywords-label">
                                🔍 Query Expansion:
                              </span>
                              <div className="rag-keywords-chips">
                                {msg.expanded_keywords.map((kw, i) => (
                                  <span key={i} className="rag-keyword-chip">
                                    {kw}
                                  </span>
                                ))}
                              </div>
                            </div>
                          )}

                        {/* 2. Reasoning Accordion (Option A Feature) */}
                        {msg.reasoning_content && (
                          <div className="rag-thought-box">
                            <button
                              type="button"
                              className="rag-thought-toggle"
                              onClick={() => toggleReasoning(msg.id)}
                            >
                              <div className="rag-thought-title">
                                <span className="thought-icon">🧠</span>
                                <span>Chain of Thought & Legal Planning</span>
                              </div>
                              <span className="thought-chevron">
                                {isReasoningOpen ? "▲ Collapse" : "▼ View Thinking Process"}
                              </span>
                            </button>

                            {isReasoningOpen && (
                              <div className="rag-thought-content">
                                <pre className="rag-thought-pre">
                                  {msg.reasoning_content}
                                </pre>
                              </div>
                            )}
                          </div>
                        )}

                        {/* 3. Security Warnings Banner (if any) */}
                        {msg.security_warnings &&
                          msg.security_warnings.length > 0 && (
                            <div className="rag-security-warning">
                              <span style={{ fontSize: "1rem" }}>⚠️</span>
                              <div>
                                <strong>Compliance Advisory:</strong>
                                <ul>
                                  {msg.security_warnings.map((w, wi) => (
                                    <li key={wi}>{w}</li>
                                  ))}
                                </ul>
                              </div>
                            </div>
                          )}

                        {/* 4. Main Synthesized Response Markdown */}
                        <div className="response-markdown-body">
                          {formatMessageText(getMessageText(msg.content), msg.id)}
                        </div>

                        {/* 5. Interactive Retrieved Sources & Legal Citations Drawer */}
                        {msg.retrieved_chunks &&
                          msg.retrieved_chunks.length > 0 && (
                            <div className="rag-sources-container">
                              <button
                                type="button"
                                className="rag-sources-toggle"
                                onClick={() => toggleSources(msg.id)}
                              >
                                <div className="rag-sources-title">
                                  <span className="sources-icon">📚</span>
                                  <span>
                                    Statutory Citations & Authority Excerpts (
                                    {msg.retrieved_chunks.length})
                                  </span>
                                </div>
                                <span className="sources-chevron">
                                  {isSourcesOpen
                                    ? "▲ Hide Legal Authorities"
                                    : "▼ View Citations & Sources"}
                                </span>
                              </button>

                              {isSourcesOpen && (
                                <div className="rag-sources-grid">
                                  {msg.retrieved_chunks.map((chunk, cIdx) => {
                                    const sourceTitle = formatSourceTitle(
                                      chunk.metadata,
                                      cIdx
                                    );
                                    const page =
                                      chunk.metadata?.page_number ||
                                      chunk.metadata?.page;
                                    const docType =
                                      chunk.metadata?.document_type ||
                                      (chunk.metadata && typeof chunk.metadata === "object" && "doc_type" in chunk.metadata ? String(chunk.metadata.doc_type) : undefined);
                                    const scoreValue =
                                      chunk.final_rerank_score !== undefined
                                        ? chunk.final_rerank_score
                                        : chunk.score;
                                    const badgeProps = getScoreBadgeProps(scoreValue);
                                    const chunkBtnId = `copy_chunk_${msg.id}_${cIdx}`;

                                    return (
                                      <div key={cIdx} className="rag-source-card">
                                        <div className="rag-source-header">
                                          <div className="rag-source-meta">
                                            <span className="rag-source-icon">📄</span>
                                            <span className="rag-source-name">
                                              {sourceTitle}
                                            </span>
                                            {page !== undefined && page !== null && (
                                              <span className="rag-source-page">
                                                Page {String(page)}
                                              </span>
                                            )}
                                            {docType && (
                                              <span className="rag-source-doctype">
                                                {String(docType)}
                                              </span>
                                            )}
                                          </div>
                                          <div className="rag-source-actions">
                                            <span
                                              className={`rag-source-score ${badgeProps.className}`}
                                              title={`Confidence Score: ${
                                                typeof scoreValue === "number"
                                                  ? scoreValue.toFixed(3)
                                                  : scoreValue
                                              }`}
                                            >
                                              {badgeProps.label}
                                            </span>
                                            <button
                                              id={chunkBtnId}
                                              className="rag-source-copy-btn"
                                              onClick={() =>
                                                handleCopyChunk(
                                                  chunk.content,
                                                  chunkBtnId
                                                )
                                              }
                                            >
                                              Copy Citation
                                            </button>
                                          </div>
                                        </div>
                                        <div className="rag-source-excerpt">
                                          {chunk.content}
                                        </div>
                                      </div>
                                    );
                                  })}
                                </div>
                              )}
                            </div>
                          )}

                        {/* 6. Execution Telemetry & Workflow Pipeline Trace */}
                        <div className="rag-telemetry-container">
                          <div className="rag-telemetry-stats">
                            {msg.total_execution_time_ms !== undefined && (
                              <span className="telemetry-chip" title="Total processing latency">
                                ⏱️ {Math.round(msg.total_execution_time_ms)} ms
                              </span>
                            )}
                            {msg.token_usage?.total_query_tokens !== undefined && (
                              <span className="telemetry-chip" title="Total tokens consumed">
                                🪙 {msg.token_usage.total_query_tokens.toLocaleString()} tokens
                              </span>
                            )}
                            {msg.retrieved_chunks && msg.retrieved_chunks.length > 0 && (
                              <span className="telemetry-chip" title="Statutory citations retrieved and reranked">
                                📑 {msg.retrieved_chunks.length} chunks analyzed
                              </span>
                            )}
                            {msg.web_search_used && (
                              <span className="telemetry-chip web-search" title="Live web telemetry active">
                                🌐 Web Telemetry
                              </span>
                            )}

                            {/* Workflow Trace Toggle */}
                            {msg.workflow_trace && msg.workflow_trace.length > 0 && (
                              <button
                                type="button"
                                className="trace-toggle-btn"
                                onClick={() => toggleTrace(msg.id)}
                              >
                                {isTraceOpen
                                  ? "Hide Pipeline Trace ▲"
                                  : "Inspect Pipeline Trace ▼"}
                              </button>
                            )}

                            {/* Copy Full Message Button */}
                            <button
                              type="button"
                              className="copy-response-btn"
                              onClick={() =>
                                handleCopyMessage(
                                  getMessageText(msg.content),
                                  msg.id
                                )
                              }
                            >
                              {copiedMsgId === msg.id ? "✓ Copied" : "📋 Copy Analysis"}
                            </button>
                          </div>

                          {/* Collapsible Workflow Trace Breakdown */}
                          {isTraceOpen &&
                            msg.workflow_trace &&
                            msg.workflow_trace.length > 0 && (
                              <div className="rag-trace-timeline">
                                <div className="rag-trace-title">
                                  Multi-Stage Pipeline Execution Breakdown:
                                </div>
                                <div className="rag-trace-steps">
                                  {msg.workflow_trace.map((step, sIdx) => (
                                    <div key={sIdx} className="rag-trace-step">
                                      <div className="step-number">{sIdx + 1}</div>
                                      <div className="step-info">
                                        <div className="step-name">
                                          {step.step_name}
                                        </div>
                                        <div className="step-time">
                                          {step.execution_time_ms !== undefined
                                            ? `${step.execution_time_ms.toFixed(1)} ms`
                                            : ""}
                                        </div>
                                      </div>
                                    </div>
                                  ))}
                                </div>
                              </div>
                            )}
                        </div>
                      </div>
                    </div>
                  </div>
                );
              })}

              {/* Generating Loading State (Left-aligned) */}
              {isGenerating && (
                <div className="message-row assistant">
                  <div className="message-content-wrap assistant-wrap">
                    <div
                      className="message-avatar-wrap assistant-avatar"
                      title="ARG Tax & Legal AI"
                    >
                      <span>⚖️</span>
                    </div>
                    <div className="message-bubble assistant-card assistant-loading-card">
                      <div className="assistant-card-header">
                        <div className="assistant-badge-info">
                          <span className="assistant-name">ARG Tax & Corporate AI</span>
                          <span className="assistant-tag pulse-tag">Synthesizing Advisory</span>
                        </div>
                      </div>
                      <div className="loading-content-row">
                        <div className="typing-indicator">
                          <div className="typing-dot"></div>
                          <div className="typing-dot"></div>
                          <div className="typing-dot"></div>
                        </div>
                        <span className="loading-status-text">
                          Searching statutory vectors, reranking FBR & SECP jurisprudence, and synthesizing compliance guidance...
                        </span>
                      </div>
                    </div>
                  </div>
                </div>
              )}

              {/* Error Banner */}
              {errorMessage && (
                <div className="message-row error-row">
                  <div className="error-banner">
                    <span>⚠️</span>
                    <span>{errorMessage}</span>
                    <button
                      type="button"
                      onClick={() => setErrorMessage("")}
                      style={{
                        marginLeft: "auto",
                        background: "transparent",
                        border: "none",
                        cursor: "pointer",
                        fontWeight: 700,
                      }}
                      title="Dismiss error"
                    >
                      ✕
                    </button>
                  </div>
                </div>
              )}

              <div ref={messagesEndRef} />
            </div>
          </section>
        )}

        {/* Input Panel Area */}
        <footer className="input-panel">
          <div className="input-panel-inner">
            {/* Attached Files List Preview */}
            {(attachedFiles.length > 0 || isReadingAttachments) && (
              <div className="attached-files-preview">
                {attachedFiles.map((f) => (
                  <div key={f.id} className="attached-file-chip">
                    {f.type === "image" && f.data_url ? (
                      <img src={f.data_url} alt={f.name} className="attached-file-thumb" />
                    ) : (
                      <span className="attachment-icon">{getFileIcon(f.type)}</span>
                    )}
                    <div className="attached-file-info">
                      <span className="attached-file-name" title={f.name}>
                        {f.name}
                      </span>
                      {f.size && (
                        <span className="attached-file-size">
                          {formatFileSize(f.size)}
                        </span>
                      )}
                    </div>
                    <button
                      type="button"
                      onClick={() => removeAttachedFile(f.id)}
                      className="attached-file-remove"
                      title="Remove file"
                    >
                      ✕
                    </button>
                  </div>
                ))}
                {isReadingAttachments && (
                  <div className="attaching-status-chip">
                    <span className="spinner-mini"></span>
                    <span>Reading attachments...</span>
                  </div>
                )}
              </div>
            )}

            <div className="input-container">
              {/* File Attachment Input (hidden) */}
              <input
                type="file"
                ref={fileInputRef}
                onChange={handleFileUpload}
                multiple
                accept=".pdf,.doc,.docx,.txt,.csv,.md,.json,.xml,.log,.sql,.png,.jpg,.jpeg,.webp,.svg"
                style={{ display: "none" }}
              />

              {/* Attachment Button */}
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                disabled={isGenerating || isReadingAttachments}
                className="attachment-button"
                title="Attach PDF, Word doc, text, or image"
              >
                <svg
                  width="20"
                  height="20"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                >
                  <path d="M21.44 11.05l-9.19 9.19a6 6 0 0 1-8.49-8.49l9.19-9.19a4 4 0 0 1 5.66 5.66l-9.2 9.19a2 2 0 0 1-2.83-2.83l8.49-8.48" />
                </svg>
              </button>

              <textarea
                ref={textareaRef}
                className="chat-input"
                rows={1}
                value={inputValue}
                onChange={(e) => {
                  setInputValue(e.target.value);
                  e.target.style.height = "auto";
                  e.target.style.height = `${Math.min(e.target.scrollHeight, 140)}px`;
                }}
                onKeyDown={handleKeyDown}
                placeholder="Ask about Pakistani tax law, Section notices, SECP compliance..."
                disabled={isGenerating}
              />

              <button
                className="send-button"
                onClick={() => handleSend(inputValue)}
                disabled={
                  (!inputValue.trim() && attachedFiles.length === 0) ||
                  isGenerating
                }
              >
                <svg
                  className="send-icon-svg"
                  viewBox="0 0 24 24"
                  xmlns="http://www.w3.org/2000/svg"
                >
                  <path d="M2.01 21L23 12 2.01 3 2 10l15 2-15 2z" />
                </svg>
              </button>
            </div>
          </div>
          <div className="input-footer-text">
            ARG Legal & Tax Intelligence • Statutory context indexed from FBR & SECP frameworks.
          </div>
        </footer>
      </main>

      {/* Backend API URL Configuration Modal */}
      {showConfigModal && (
        <div className="modal-backdrop" onClick={() => setShowConfigModal(false)}>
          <div className="modal-content" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <h3>⚙️ Backend API Configuration</h3>
              <button
                className="modal-close-btn"
                onClick={() => setShowConfigModal(false)}
              >
                ✕
              </button>
            </div>
            <div className="modal-body">
              <label htmlFor="backend-url-input">RAG Backend Base URL:</label>
              <input
                id="backend-url-input"
                type="text"
                className="modal-input"
                value={customBackendInput}
                onChange={(e) => setCustomBackendInput(e.target.value)}
                placeholder="http://localhost:8000"
              />
              <p className="modal-hint">
                The frontend sends requests to <code>{customBackendInput.replace(/\/+$/, "")}/api/v2/query</code>.
              </p>
            </div>
            <div className="modal-footer">
              <button
                className="modal-secondary-btn"
                onClick={() => {
                  setCustomBackendInput(DEFAULT_BACKEND_URL);
                }}
              >
                Reset Default
              </button>
              <button className="modal-primary-btn" onClick={saveBackendUrl}>
                Save Changes
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
