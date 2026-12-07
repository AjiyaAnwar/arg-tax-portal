import sys, asyncio
sys.path.insert(0, 'src')
from dotenv import load_dotenv
load_dotenv()
from nvidia_rag.rag_server.nodes.retrieval_engine import MultiStageRetrievalEngine

async def main():
    engine = MultiStageRetrievalEngine()
    res = await engine.execute(
        ['Explain Chapter VI special audit rule 40 sale tax rules, 2006?'],
        ['rule', '40', 'special audit', 'Chapter VI']
    )
    final_chunks, trace, tokens = res
    
    print("=== STAGE RESULTS ===")
    for s in trace['sub_stages']:
        stage = s['stage']
        time_ms = s['execution_time_ms']
        passed = s.get('passed_chunks', '-')
        rejected = s.get('rejected_chunks', '-')
        print(f"  {stage}: time={time_ms}ms, passed={passed}, rejected={rejected}")
    
    counts = trace['counts']
    print(f"\nFINAL COUNTS: initial={counts['initial_retrieved']}, after_filter={counts['after_filter']}, final={counts['final_selected']}")
    print(f"\nTop chunk score: {final_chunks[0].get('final_rerank_score', 'N/A')}")
    print(f"Top chunk filter_status: {final_chunks[0].get('filter_status', 'N/A')}")
    print(f"Top chunk content[:200]: {final_chunks[0]['content'][:200]}")

asyncio.run(main())
