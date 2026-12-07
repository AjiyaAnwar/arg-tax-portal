#!/usr/bin/env python3
"""
CLI Test Script for Custom Multi-Stage ReAct RAG Bot.
Sends query requests to the /api/v2/query REST endpoint and formats output.
"""

import sys
import json
import requests
import argparse

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

def test_rag_query(query_str: str, server_url: str = "http://127.0.0.1:8000"):
    endpoint = f"{server_url.rstrip('/')}/api/v2/query"
    payload = {
        "query": query_str,
        "user_id": "test_user_session_1"
    }

    print("\n" + "=" * 80)
    print(f"🚀 SENDING RAG QUERY: '{query_str}'")
    print(f"🔗 TARGET ENDPOINT: {endpoint}")
    print("=" * 80)

    try:
        response = requests.post(endpoint, json=payload, timeout=120)
        if response.status_code != 200:
            print(f"❌ Error HTTP {response.status_code}: {response.text}")
            return

        data = response.json()
        print("\n✅ RESPONSE RECEIVED SUCCESSFULLY!\n")

        print(f"📌 Query ID: {data.get('query_id')}")
        print(f"⏱️ Total Execution Time: {data.get('total_execution_time_ms')} ms")
        print(f"🔑 Extracted Search Keywords: {data.get('expanded_keywords')}")
        print(f"📊 Chunk Counts -> Retrieved: {data.get('retrieved_chunk_count')}, Filtered: {data.get('filtered_chunk_count')}, Final: {data.get('final_chunk_count')}")
        print(f"🌐 Web Search Triggered: {data.get('web_search_used')}")

        print("\n" + "-" * 80)
        print("🧠 REASONING / THINKING BLOCK:")
        print("-" * 80)
        print(data.get("reasoning_content") or "None")

        print("\n" + "-" * 80)
        print("💡 AGENT FINAL RESPONSE:")
        print("-" * 80)
        print(data.get("final_response"))
        print("-" * 80)

        print("\n📊 TOKEN USAGE BREAKDOWN:")
        tokens = data.get("token_usage", {})
        print(f"  • Query Expansion Tokens: {tokens.get('query_expansion_tokens')}")
        print(f"  • Retrieval Stage Tokens: {tokens.get('retrieval_stage_tokens')}")
        print(f"  • Agent Generation Tokens: {tokens.get('agent_generation_tokens')}")
        print(f"  👉 TOTAL QUERY TOKENS: {tokens.get('total_query_tokens')}")

        print("\n" + "=" * 80)
        print("🔍 PIPELINE STAGE BREAKDOWN & TRACE:")
        print("=" * 80)

        for step in data.get("workflow_trace", []):
            name = step.get("step_name")
            time_ms = step.get("execution_time_ms")
            details = step.get("details", {})

            if "query_expansion" in name:
                print(f"\n🚀 [STAGE: QUERY EXPANSION & KEYWORD EXTRACTION] ({time_ms} ms)")
                out = details.get("output", {})
                exp_queries = out.get("expanded_queries", [])
                keywords = out.get("keywords", [])
                hints = out.get("search_hints", "")
                if hints:
                    print("  • 🌐 Google Search Context Hints (Query Expander):")
                    for hline in hints.strip().split("\n"):
                        if hline.strip():
                            print(f"    {hline}")
                print("  • Expanded Sub-Queries:")
                for eq in exp_queries:
                    print(f"    - \"{eq}\"")
                print(f"  • Extracted Domain Keywords (LLM): {keywords}")

            elif "retrieval" in name:
                print(f"\n📚 [STAGE: KNOWLEDGE RETRIEVAL & MULTI-STAGE RERANKING] ({time_ms} ms)")
                sub_stages = details.get("sub_stages", [])
                counts = details.get("counts", {})
                print(f"  • Chunk Counts: Retrieved {counts.get('initial_retrieved')} -> Filtered {counts.get('after_filter')} -> Final Selected {counts.get('final_selected')}")
                print("  • Pipeline Sub-Steps:")
                for sub in sub_stages:
                    st_name = sub.get("stage")
                    st_time = sub.get("execution_time_ms")
                    if "1_hybrid_retrieval" in st_name:
                        print(f"    1. Hybrid Retrieval & RRF: {sub.get('candidate_count')} candidates ({st_time} ms)")
                    elif "2_primary_rerank" in st_name:
                        print(f"    2. Primary Pass Reranking [{sub.get('rerank_model')}]: ({st_time} ms)")
                    elif "3_relevancy_chunk_filtering" in st_name:
                        print(f"    3. Relevancy & Safety Chunk Filter [{sub.get('relevancy_filter_model')}]: Passed {sub.get('passed_chunks')}, Rejected {sub.get('rejected_chunks')} ({st_time} ms)")
                    elif "4_secondary_precision_rerank" in st_name:
                        print(f"    4. Secondary Precision Reranking [{sub.get('secondary_rerank_model')}]: Top {sub.get('final_top_k')} chunks ({st_time} ms)")

                # Display retrieved chunks
                chunks = data.get("retrieved_chunks", [])
                if chunks:
                    print("\n  📄 RETRIEVED KNOWLEDGE CHUNKS:")
                    for idx, chk in enumerate(chunks, 1):
                        meta = chk.get("metadata", {})
                        src = meta.get("source", "unknown")
                        pg = meta.get("page", "-")
                        score = chk.get("final_rerank_score", chk.get("dense_score", 0.0))
                        content = chk.get("content", "").strip()
                        print(f"    ----------------------------------------------------")
                        print(f"    Chunk #{idx} | Source: {src} (Page {pg}) | Score: {score}")
                        print(f"    Content: {content[:300]}..." if len(content) > 300 else f"    Content: {content}")
                    print(f"    ----------------------------------------------------")

            elif "guardrail" in name:
                print(f"\n🛡️ [STAGE: SAFETY GUARDRAIL] ({time_ms} ms)")
                print(f"  • Status: Safe={details.get('is_safe')} (Model: {details.get('model')})")

            elif "web_search" in name:
                print(f"\n🌐 [STAGE: WEB SEARCH TOOL EXECUTION] ({time_ms} ms)")
                print(f"  • Query: \"{details.get('query')}\" (Tool: {details.get('tool')})")
                snips = details.get("results_snippet", "")
                if snips:
                    print("  • 🌐 Web Search Snippets & Citations (Agent ReAct Tool):")
                    for sblock in snips.strip().split("\n\n"):
                        for sl in sblock.split("\n"):
                            print(f"    {sl}")
                        print("    " + "-" * 50)

    except requests.exceptions.ConnectionError:
        print(f"\n❌ Connection Error: Unable to connect to backend server at '{server_url}'.")
        print("   Make sure your server is running using:")
        print("   docker-compose -f deploy/compose/docker-compose.custom.yml up -d")
        print("   OR")
        print("   uv run uvicorn nvidia_rag.rag_server.server:app --port 8000 --reload")
    except Exception as e:
        print(f"\n❌ Unexpected Exception: {e}")

def main():
    parser = argparse.ArgumentParser(description="Test RAG Bot backend pipeline.")
    parser.add_argument("--query", "-q", default="Explain how hybrid vector retrieval, double reranking, and filter models work.", help="Query string to test.")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="RAG Server URL.")
    args = parser.parse_args()

    test_rag_query(args.query, args.url)

if __name__ == "__main__":
    main()
