import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
import yaml
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from pydantic import BaseModel, Field

from nvidia_rag.utils.env_utils import get_env_bool, get_env_str

logger = logging.getLogger(__name__)

DEFAULT_EXPANSION_PROMPT = """You are an expert legal search query expansion and keyword generation module for Pakistan Tax, Corporate, Securities & Compliance Law.
Given a user query (and optional conversation context), generate 4 to 6 semantic search variations/sub-queries and a list of key statutory entities/terms to maximize recall in both dense vector search and sparse keyword search.

Return ONLY a raw JSON object containing:
{
  "governing_statute": "Exact Act/Ordinance name",
  "applicable_sections": ["Section X(Y)", "Rule Z"],
  "expanded_queries": ["Query 1", "Query 2"],
  "keywords": ["Statute Name", "Section Citation", "Domain Keyword"]
}
"""

GREETING_WORDS = {
    "hello",
    "hi",
    "hey",
    "salam",
    "assalam",
    "assalam o alaikum",
    "assalam o alaykum",
    "assalamualaikum",
    "good morning",
    "good afternoon",
    "good evening",
    "how are you",
    "who are you",
    "what can you do",
    "help",
    "start",
    "hi there",
    "hello there",
}


def is_conversational_greeting(query: str, has_context: bool = False) -> bool:
    """Return True if query is a simple greeting/intro with no attached context."""
    if has_context:
        return False
    cleaned = query.strip().lower()
    cleaned_simple = re.sub(r"[^\w\s]", "", cleaned)
    if cleaned_simple in GREETING_WORDS or cleaned in GREETING_WORDS:
        return True
    words = cleaned_simple.split()
    return len(words) <= 2 and any(w in words for w in ["hello", "hi", "hey", "salam"])


def load_expansion_prompt() -> str:
    yaml_path = Path(__file__).parent.parent / "prompts_custom.yaml"
    if yaml_path.is_file():
        try:
            with open(yaml_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
                if data and "query_expander_prompt" in data:
                    return data["query_expander_prompt"].get(
                        "system", DEFAULT_EXPANSION_PROMPT
                    )
        except Exception as e:
            logger.warning(f"Error loading custom prompt from YAML: {e}")
    return DEFAULT_EXPANSION_PROMPT


def _extract_token_counts(raw_result: Any) -> Tuple[int, int]:
    """Extract (prompt_tokens, completion_tokens) from LangChain AIMessage metadata."""
    usage = getattr(raw_result, "usage_metadata", None)
    if isinstance(usage, dict) and (usage.get("input_tokens") or usage.get("output_tokens")):
        return int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))
    resp_meta = getattr(raw_result, "response_metadata", None) or {}
    token_usage = resp_meta.get("token_usage") or resp_meta.get("usage") or {}
    if isinstance(token_usage, dict) and (
        token_usage.get("prompt_tokens") or token_usage.get("completion_tokens")
    ):
        return int(token_usage.get("prompt_tokens", 0)), int(
            token_usage.get("completion_tokens", 0)
        )
    return 0, 0


def _build_chat_llm(
    model_name: str,
    api_key: str,
    base_url: str,
    temperature: float = 0.2,
    max_tokens: int = 1200,
):
    is_nvidia = "nvidia" in base_url.lower()
    if is_nvidia:
        return ChatNVIDIA(
            model=model_name,
            nvidia_api_key=api_key,
            base_url=base_url,
            temperature=temperature,
            max_completion_tokens=max_tokens,
        )
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=model_name,
        api_key=api_key,
        base_url=base_url if base_url else None,
        temperature=temperature,
        max_completion_tokens=max_tokens,
    )


class ExpandedQueryOutput(BaseModel):
    expanded_queries: List[str] = Field(
        description="Sub-queries and rephrased search variations."
    )
    keywords: List[str] = Field(
        description="Extracted key domain terms and entity keywords for sparse search."
    )


class QueryExpanderNode:
    def __init__(self):
        self.model_name = get_env_str("LLM_MODEL_NAME", "meta/llama-3.1-70b-instruct")
        self.api_key = get_env_str("LLM_API_KEY", "")
        self.base_url = get_env_str("LLM_BASE_URL", "https://integrate.api.nvidia.com/v1")
        self.serpapi_api_key = get_env_str("SERPAPI_API_KEY", "")
        self.google_api_key = get_env_str("GOOGLE_SEARCH_API_KEY", "")
        self.google_cse_id = get_env_str("GOOGLE_CSE_ID", "")
        self.tavily_api_key = get_env_str("TAVILY_API_KEY", "")

    async def _fetch_web_search_hints(self, query: str) -> str:
        """
        Queries web search providers (SerpAPI / Google CSE / Tavily) for live statutory hints
        only when web search fallback is enabled.
        """
        if not get_env_bool("ENABLE_WEB_SEARCH_FALLBACK", True):
            return ""

        hints: List[str] = []

        if self.serpapi_api_key and not self.serpapi_api_key.startswith("your_"):
            try:
                params = {
                    "engine": "google",
                    "q": f"{query} Pakistan law FBR SECP",
                    "api_key": self.serpapi_api_key,
                    "num": 4,
                    "gl": "pk",
                    "hl": "en",
                }
                async with httpx.AsyncClient(timeout=4.0) as client:
                    resp = await client.get("https://serpapi.com/search", params=params)
                    if resp.status_code == 200:
                        data = resp.json()
                        for item in data.get("organic_results", [])[:4]:
                            title = item.get("title", "")
                            snippet = item.get("snippet", "")
                            if title or snippet:
                                hints.append(f"• {title}: {snippet}")
            except Exception as e:
                logger.debug(f"SerpAPI hint fetch error: {e}")

        if (
            not hints
            and self.google_api_key
            and self.google_cse_id
            and not self.google_api_key.startswith("your_")
        ):
            try:
                url = "https://www.googleapis.com/customsearch/v1"
                params = {
                    "key": self.google_api_key,
                    "cx": self.google_cse_id,
                    "q": f"{query} Pakistan law FBR SECP",
                    "num": 3,
                }
                async with httpx.AsyncClient(timeout=4.0) as client:
                    resp = await client.get(url, params=params)
                    if resp.status_code == 200:
                        items = resp.json().get("items", [])
                        for item in items[:3]:
                            title = item.get("title", "")
                            snippet = item.get("snippet", "")
                            if title or snippet:
                                hints.append(f"• {title}: {snippet}")
            except Exception as e:
                logger.debug(f"Google CSE hint fetch error: {e}")

        if (
            not hints
            and self.tavily_api_key
            and not self.tavily_api_key.startswith("your_")
        ):
            try:
                async with httpx.AsyncClient(timeout=4.0) as client:
                    t_resp = await client.post(
                        "https://api.tavily.com/search",
                        json={
                            "api_key": self.tavily_api_key,
                            "query": f"{query} Pakistan law FBR SECP",
                            "max_results": 3,
                        },
                    )
                    if t_resp.status_code == 200:
                        for r in t_resp.json().get("results", [])[:3]:
                            hints.append(f"• {r.get('title')}: {r.get('content')}")
            except Exception as te:
                logger.debug(f"Tavily hint fetch error: {te}")

        return "\n".join(hints)

    def _format_recent_history(
        self, messages: Optional[List[Dict[str, Any]]], current_query: str
    ) -> str:
        """Build a concise conversation context snippet for resolving follow-up questions."""
        if not messages:
            return ""
        history_turns = (
            messages[:-1]
            if messages
            and str(messages[-1].get("content", "")).strip() == current_query.strip()
            else messages
        )
        recent = history_turns[-4:]
        lines = []
        for m in recent:
            role = str(m.get("role", "")).lower()
            content = str(m.get("content", "")).strip()
            if not content:
                continue
            label = "User" if role in ("user", "human") else "Assistant"
            lines.append(f"{label}: {content[:400]}")
        return "\n".join(lines)

    async def execute(
        self,
        user_query: str,
        context_hints: str = "",
        messages: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Executes query expansion and keyword generation using LLM + conversation history
        + optional web search hints + attached document context.
        """
        start_time = time.time()

        if is_conversational_greeting(user_query, has_context=bool(context_hints)):
            elapsed = round((time.time() - start_time) * 1000, 2)
            return (
                {"expanded_queries": [user_query], "keywords": []},
                {
                    "execution_time_ms": elapsed,
                    "is_greeting": True,
                    "output": {"expanded_queries": [user_query], "keywords": []},
                    "tokens": {
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                    },
                },
            )

        history_snippet = self._format_recent_history(messages, user_query)
        search_hints = await self._fetch_web_search_hints(user_query)

        system_instruction = load_expansion_prompt()
        expanded_queries: List[str] = []
        keywords: List[str] = []
        prompt_tokens = 0
        completion_tokens = 0

        try:
            llm = _build_chat_llm(
                model_name=self.model_name,
                api_key=self.api_key,
                base_url=self.base_url,
                temperature=0.2,
                max_tokens=1200,
            )

            user_msg_content = f"User Question: {user_query}\n\n"
            if history_snippet:
                user_msg_content += (
                    f"Recent Conversation History (resolve any follow-up references using this):\n"
                    f"{history_snippet}\n\n"
                )
            if context_hints:
                truncated_context = context_hints[:1500] + (
                    "..." if len(context_hints) > 1500 else ""
                )
                user_msg_content += (
                    f"User Attached Document Excerpt:\n{truncated_context}\n\n"
                )
            if search_hints:
                user_msg_content += (
                    f"Live Web Search Findings & Legal Hints:\n{search_hints}\n\n"
                )
            user_msg_content += (
                "Identify the exact statute and sections, resolve any follow-up context, "
                "and output ONLY the JSON object."
            )

            raw_result = await llm.ainvoke(
                [
                    SystemMessage(content=system_instruction),
                    HumanMessage(content=user_msg_content),
                ]
            )

            prompt_tokens, completion_tokens = _extract_token_counts(raw_result)

            resp_str = ""
            if hasattr(raw_result, "content"):
                if isinstance(raw_result.content, str):
                    resp_str = raw_result.content
                elif isinstance(raw_result.content, list):
                    resp_str = " ".join(str(item) for item in raw_result.content)
            if not resp_str:
                resp_str = str(raw_result)

            resp_clean = re.sub(
                r"<(?:think|thought|reasoning)>.*?</(?:think|thought|reasoning)>",
                "",
                resp_str,
                flags=re.DOTALL,
            ).strip()
            resp_clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", resp_clean).strip()

            json_match = re.search(r"\{.*\}", resp_clean, re.DOTALL)
            if json_match:
                try:
                    parsed = json.loads(json_match.group(0))
                    statute = parsed.get("governing_statute", "")
                    sections = parsed.get("applicable_sections", [])
                    expanded_queries = [
                        q.strip()
                        for q in parsed.get("expanded_queries", [])
                        if isinstance(q, str) and len(q.strip()) > 4
                    ]
                    keywords = [
                        k.strip()
                        for k in parsed.get("keywords", [])
                        if isinstance(k, str) and len(k.strip()) >= 2
                    ]

                    if isinstance(sections, list):
                        for sec in reversed(sections):
                            if isinstance(sec, str) and sec.strip() and sec.strip() not in keywords:
                                keywords.insert(0, sec.strip())
                    if isinstance(statute, str) and statute.strip() and statute.strip() not in keywords:
                        keywords.insert(0, statute.strip())
                except Exception:
                    pass

            if len(keywords) < 4:
                extracted_kw = re.findall(
                    r"\b(?:Rule|Section|Chapter|SRO|Schedule|Companies Act|Sales Tax|Income Tax|Securities Act|AML|FBR|SECP)\s*\d*[A-Za-z0-9()]*\b",
                    user_query,
                    re.IGNORECASE,
                )
                extracted_words = [
                    w.strip("?,.!\"'") for w in user_query.split() if len(w.strip("?,.!\"'")) > 3
                ]
                keywords = list(dict.fromkeys(keywords + extracted_kw + extracted_words))[:12]

            if not expanded_queries:
                expanded_queries = [user_query]
            if user_query not in expanded_queries:
                expanded_queries.insert(0, user_query)

            if prompt_tokens == 0 and completion_tokens == 0:
                prompt_tokens = max(
                    1, (len(system_instruction) + len(user_msg_content)) // 4
                )
                completion_tokens = max(
                    1, (len(str(expanded_queries)) + len(str(keywords))) // 4
                )

        except Exception as e:
            logger.error(f"Query expansion failed: {e}. Falling back to regex keyword extraction.")
            expanded_queries = [user_query]
            extracted_kw = re.findall(
                r"\b(?:Rule|Section|Chapter|SRO|Schedule|Companies|Sales Tax|Income Tax|Securities|FBR|SECP)\s*\d*[A-Za-z0-9()]*\b",
                user_query,
                re.IGNORECASE,
            )
            extracted_words = [
                w.strip("?,.!\"'") for w in user_query.split() if len(w.strip("?,.!\"'")) > 2
            ]
            keywords = list(dict.fromkeys(extracted_kw + extracted_words))[:12]

        elapsed_ms = round((time.time() - start_time) * 1000, 2)
        total_tokens = prompt_tokens + completion_tokens

        tokens = {
            "step_name": "query_expansion_and_keyword_generation",
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        }

        workflow_detail = {
            "step": "query_expansion",
            "status": "COMPLETED",
            "execution_time_ms": elapsed_ms,
            "input_query": user_query,
            "history_used": bool(history_snippet),
            "search_hints_used": bool(search_hints),
            "output": {
                "expanded_queries": expanded_queries,
                "keywords": keywords,
                "search_hints": search_hints,
            },
            "tokens": tokens,
        }

        output = {
            "expanded_queries": expanded_queries,
            "keywords": keywords,
        }

        return output, workflow_detail
