"""Evaluation script: run retrieval evaluation on the QA dataset.

Usage:
    python scripts/evaluate.py                  # Run full evaluation
    python scripts/evaluate.py --top-k 10       # Evaluate with top-10 retrieval
    python scripts/evaluate.py --verbose        # Show detailed per-question results
"""

import argparse
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval.evaluator import Evaluator


def print_summary(summary):
    print(f"\n{'='*50}")
    print(f"  Evaluation Results")
    print(f"{'='*50}")
    print(f"  Total Questions: {summary.total_questions}")
    print(f"  Recall@1: {summary.mean_recall_at_1:.1%}")
    print(f"  Recall@3: {summary.mean_recall_at_3:.1%}")
    print(f"  Recall@5: {summary.mean_recall_at_5:.1%}")
    print(f"  MRR:      {summary.mean_mrr:.4f}")
    print(f"  QA Source: {summary.qa_source}")
    if summary.by_intent:
        print(f"\n  By Intent:")
        for intent, m in summary.by_intent.items():
            print(f"    {intent}: count={m['count']}, R@5={m['recall_at_5']:.1%}, MRR={m['mrr']:.4f}")
    print(f"{'='*50}\n")


def main():
    parser = argparse.ArgumentParser(description="Evaluate TRPG Log RAG retrieval quality")
    parser.add_argument("--top-k", type=int, default=5,
                        help="Top-K for retrieval (default: 5)")
    parser.add_argument("--verbose", action="store_true",
                        help="Show detailed results for each question")

    args = parser.parse_args()

    evaluator = Evaluator()

    # Check if there's data in the store
    if evaluator.retriever.store.count() == 0:
        print("No data found. Run ingest first:")
        print("  python scripts/ingest.py")
        return

    print(f"\nRunning evaluation...")
    print(f"Top-K: {args.top_k}\n")

    summary = asyncio.run(evaluator.run(top_k=args.top_k))
    print_summary(summary)

    if args.verbose:
        print("\n--- 详细结果 ---\n")
        for r in summary.details:
            print(f"[{r.qa_id}] {r.question}")
            print(f"  Intent: {r.intent}")
            print(f"  R@1={r.recall_at_1:.0%} R@3={r.recall_at_3:.0%} "
                  f"R@5={r.recall_at_5:.0%} MRR={r.mrr:.4f}")
            print(f"  Matched keywords: {r.matched_keywords}")
            print(f"  Top chunk: {r.top_chunk_text[:150]}...")
            print()


if __name__ == "__main__":
    main()
