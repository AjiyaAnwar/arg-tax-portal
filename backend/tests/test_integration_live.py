import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from dotenv import load_dotenv
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BACKEND_DIR / "src"
SCRIPTS_DIR = BACKEND_DIR / "scripts"
for p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

load_dotenv(BACKEND_DIR / ".env")


def test_input_documents_discovery_and_text_extraction():
    import embed_folder

    docs_dir = BACKEND_DIR / "data" / "input_documents"
    assert docs_dir.is_dir()
    md_files = sorted(docs_dir.glob("*.md"))
    assert len(md_files) >= 25

    sample_file = docs_dir / "Central-Depositories-Act-1997.md"
    text = embed_folder.extract_text_from_file(sample_file)
    assert len(text) > 1000
    sha = embed_folder.compute_file_sha256(sample_file)
    assert len(sha) == 64


@pytest.mark.asyncio
async def test_custom_react_agent_no_hardcoded_reasoning_leak_on_greeting():
    from nvidia_rag.rag_server.agentic_rag.custom_react_agent import CustomReActRAGAgent

    agent = CustomReActRAGAgent()
    fake_msg = MagicMock()
    fake_msg.content = "Hello! I am the ARG Tax & Corporate Law AI Assistant."
    fake_msg.usage_metadata = {"input_tokens": 20, "output_tokens": 12}
    fake_msg.additional_kwargs = {}

    fake_llm = MagicMock()
    fake_llm.ainvoke = AsyncMock(return_value=fake_msg)

    with patch(
        "nvidia_rag.rag_server.agentic_rag.custom_react_agent._build_chat_llm",
        return_value=fake_llm,
    ):
        state = await agent.invoke(
            query="Hello",
            sanitized_query="Hello",
            user_id="test_user",
            messages=[{"role": "user", "content": "Hello"}],
        )

    assert "Section 39(1)(la)" not in state.reasoning_content
    assert state.retrieved_chunks == []
    assert "ARG" in state.final_response


@pytest.mark.asyncio
async def test_custom_react_agent_grounded_empty_retrieval_and_multiturn():
    from nvidia_rag.rag_server.agentic_rag.custom_react_agent import CustomReActRAGAgent

    agent = CustomReActRAGAgent()
    captured_prompts = []

    async def fake_ainvoke(messages):
        captured_prompts.append(messages[-1].content)
        m = MagicMock()
        m.content = (
            "<reasoning>Checked retrieved context: none returned for this query.</reasoning>"
            "No matching statutory excerpts were found in the indexed knowledge base."
        )
        m.usage_metadata = {"input_tokens": 40, "output_tokens": 20}
        m.additional_kwargs = {}
        return m

    fake_llm = MagicMock()
    fake_llm.ainvoke = fake_ainvoke

    with (
        patch.object(
            agent.expander_node,
            "execute",
            new=AsyncMock(
                return_value=(
                    {
                        "expanded_queries": ["Section 111 Income Tax Ordinance 2001"],
                        "keywords": ["Section 111", "Income Tax Ordinance, 2001"],
                    },
                    {"execution_time_ms": 1.0, "tokens": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10}},
                )
            ),
        ),
        patch.object(
            agent.retrieval_node,
            "execute",
            new=AsyncMock(
                return_value=(
                    [],
                    {
                        "total_retrieval_time_ms": 2.0,
                        "sub_stages": [],
                        "counts": {"initial_retrieved": 0, "after_filter": 0, "final_selected": 0},
                    },
                    {"total_retrieval_stage_tokens": 0},
                )
            ),
        ),
        patch.object(
            agent,
            "_node_safety_guardrail",
            new=AsyncMock(
                return_value={
                    "final_response": "",
                    "workflow_trace": [],
                    "tokens_breakdown": {},
                }
            ),
        ),
        patch(
            "nvidia_rag.rag_server.agentic_rag.custom_react_agent._build_chat_llm",
            return_value=fake_llm,
        ),
        patch.dict("os.environ", {"ENABLE_WEB_SEARCH_FALLBACK": "false"}),
    ):
        state = await agent.invoke(
            query="What are the penalties for that section?",
            sanitized_query="What are the penalties for that section?",
            user_id="test_user",
            messages=[
                {"role": "user", "content": "Explain Section 111 of Income Tax Ordinance 2001"},
                {"role": "assistant", "content": "Section 111 governs unexplained income or assets."},
                {"role": "user", "content": "What are the penalties for that section?"},
            ],
        )

    assert "Section 39(1)(la)" not in state.reasoning_content
    assert "Checked retrieved context" in state.reasoning_content
    assert any("NEVER fabricate" in p for p in captured_prompts)


def test_live_infrastructure_health_and_postgres_audit():
    from nvidia_rag.rag_server.server import app

    with TestClient(app) as client:
        r_basic = client.get("/health")
        assert r_basic.status_code == 200

        r_v2 = client.get("/api/v2/health")
        assert r_v2.status_code == 200
        data = r_v2.json()
        assert data["services"]["qdrant"]["status"] == "healthy"
        assert data["services"]["postgresql"]["status"] == "healthy"
        assert data["services"]["redis"]["status"] == "healthy"

        r_docs = client.get("/api/docs")
        assert r_docs.status_code == 200
        r_schema = client.get("/api/openapi.json")
        assert r_schema.status_code == 200
        assert "/api/v2/query" in r_schema.json()["paths"]
