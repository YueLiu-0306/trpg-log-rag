"""Query script: ask questions about TRPG logs.

Usage:
    python scripts/query.py "警长在古宅门口发现了什么？"
    python scripts/query.py "战斗是怎么开始的？" --top-k 10
    python scripts/query.py "谁触发了陷阱？" --no-llm       # Only show retrieval results
    python scripts/query.py "医生的检定结果" --session 1     # Filter by session
    python scripts/query.py "地下室的异常" --scene 古宅地下室  # Filter by scene
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from src.retriever.retriever import Retriever
from src.generator.answer import generate_answer


def main():
    parser = argparse.ArgumentParser(description="Query TRPG logs")
    parser.add_argument("question", help="Your question about the TRPG log")
    parser.add_argument("--top-k", type=int, default=config.DEFAULT_TOP_K,
                        help=f"Number of chunks to retrieve (default: {config.DEFAULT_TOP_K})")
    parser.add_argument("--session", type=int, default=None,
                        help="Filter by session ID")
    parser.add_argument("--scene", type=str, default=None,
                        help="Filter by scene name")
    parser.add_argument("--event-type", type=str, default=None,
                        help="Filter by event type (narrative/combat/dialogue/check/exploration)")
    parser.add_argument("--no-llm", action="store_true",
                        help="Skip LLM generation, only show retrieval results")
    parser.add_argument("--show-hidden", action="store_true",
                        help="Include hidden/暗骰 chunks in results")

    args = parser.parse_args()

    retriever = Retriever()

    # Check if there's data in the store
    if retriever.store.count() == 0:
        print("No data found. Run ingest first:")
        print("  python scripts/ingest.py")
        return

    print(f"\n{'='*60}")
    print(f"问题: {args.question}")
    print(f"{'='*60}")

    # Retrieve
    results = retriever.retrieve(
        query=args.question,
        top_k=args.top_k,
        session_id=args.session,
        scene=args.scene,
        event_type=args.event_type,
        exclude_hidden=not args.show_hidden,
    )

    if not results:
        print("\n未找到相关日志片段。")
        return

    # Print retrieval results
    print(f"\n--- 检索结果 (top {len(results)}) ---\n")
    for i, result in enumerate(results, 1):
        meta = result.get("metadata", {})
        score = result.get("score", 0)
        print(f"[{i}] score={score:.4f} | "
              f"scene={meta.get('scene', '?')} | "
              f"type={meta.get('event_type', '?')} | "
              f"round={meta.get('round_num', '-')}")
        text = result.get("text", "")
        # Truncate long text for display
        if len(text) > 300:
            text = text[:300] + "..."
        print(f"    {text}")
        print()

    # Generate answer (if not disabled)
    if not args.no_llm:
        print("--- LLM 回答 ---\n")
        result = generate_answer(args.question, results)

        if result["error"]:
            print(f"[错误] {result['error']}")
            print("\n(仅显示检索结果。配置 LLM_API_KEY 后可生成回答。)")
        else:
            print(result["answer"])

    print(f"\n{'='*60}")


if __name__ == "__main__":
    main()
