"""Evaluator: compute retrieval and generation metrics for TRPG Log RAG.

Metrics:
1. Recall@k: For each QA, did the retriever return a chunk containing gold keywords?
2. MRR (Mean Reciprocal Rank): How high was the first correct chunk ranked?
3. (Optional) Answer quality: LLM-graded faithfulness

Usage:
    from eval.evaluator import Evaluator
    evaluator = Evaluator()
    results = evaluator.run()
    print(results.summary())
"""

from typing import List, Dict, Any
from dataclasses import dataclass, field

from src.retriever.retriever import Retriever
from eval.qa_dataset import get_qa_dataset


@dataclass
class EvalResult:
    """Result of a single QA evaluation."""
    qa_id: str
    question: str
    intent: str
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    mrr: float
    top_chunk_text: str
    matched_keywords: List[str] = field(default_factory=list)


@dataclass
class EvalSummary:
    """Aggregated evaluation metrics."""
    total_questions: int
    mean_recall_at_1: float
    mean_recall_at_3: float
    mean_recall_at_5: float
    mean_mrr: float
    by_intent: Dict[str, Dict[str, float]] = field(default_factory=dict)
    details: List[EvalResult] = field(default_factory=list)


class Evaluator:
    """Evaluate retrieval quality on the QA dataset."""

    def __init__(self, retriever: Retriever = None):
        self.retriever = retriever or Retriever()
        self.qa_dataset = get_qa_dataset()

    def _check_chunk_match(
        self,
        chunk_text: str,
        gold_keywords: List[str],
    ) -> List[str]:
        """Check which gold keywords appear in the chunk text.

        Returns:
            List of matched keywords.
        """
        return [kw for kw in gold_keywords if kw.lower() in chunk_text.lower()]

    def evaluate_single(self, qa: dict, top_k: int = 5) -> EvalResult:
        """Evaluate a single QA item.

        Args:
            qa: QA dict from the dataset.
            top_k: Number of chunks to retrieve.

        Returns:
            EvalResult for this question.
        """
        results = self.retriever.retrieve(qa["question"], top_k=top_k)

        gold_kws = qa.get("gold_chunk_keywords", [])

        recall_at_1 = 0.0
        recall_at_3 = 0.0
        recall_at_5 = 0.0
        mrr = 0.0
        matched: List[str] = []

        for i, result in enumerate(results):
            chunk_text = result.get("text", "")
            matches = self._check_chunk_match(chunk_text, gold_kws)

            if matches and not matched:
                matched = matches
                rank = i + 1
                mrr = 1.0 / rank

                if rank <= 1:
                    recall_at_1 = 1.0
                if rank <= 3:
                    recall_at_3 = 1.0
                if rank <= 5:
                    recall_at_5 = 1.0

        top_text = results[0]["text"][:200] if results else ""

        return EvalResult(
            qa_id=qa["id"],
            question=qa["question"],
            intent=qa["intent"],
            recall_at_1=recall_at_1,
            recall_at_3=recall_at_3,
            recall_at_5=recall_at_5,
            mrr=mrr,
            top_chunk_text=top_text,
            matched_keywords=matched,
        )

    def run(self, top_k: int = 5) -> EvalSummary:
        """Run evaluation on the full QA dataset.

        Args:
            top_k: Number of chunks to retrieve per question.

        Returns:
            EvalSummary with aggregated metrics.
        """
        results: List[EvalResult] = []

        for qa in self.qa_dataset:
            print(f"  [{qa['id']}] {qa['question']}")
            result = self.evaluate_single(qa, top_k=top_k)
            results.append(result)
            status = "HIT" if result.mrr > 0 else "MISS"
            print(f"    → {status} | MRR={result.mrr:.2f} | matched={result.matched_keywords}")

        # Aggregate
        n = len(results)
        mean_r1 = sum(r.recall_at_1 for r in results) / n if n else 0
        mean_r3 = sum(r.recall_at_3 for r in results) / n if n else 0
        mean_r5 = sum(r.recall_at_5 for r in results) / n if n else 0
        mean_mrr = sum(r.mrr for r in results) / n if n else 0

        # By intent
        by_intent: Dict[str, Dict[str, float]] = {}
        for intent in ["retrieval", "temporal", "reasoning"]:
            intent_results = [r for r in results if r.intent == intent]
            if intent_results:
                ni = len(intent_results)
                by_intent[intent] = {
                    "count": ni,
                    "recall_at_5": sum(r.recall_at_5 for r in intent_results) / ni,
                    "mrr": sum(r.mrr for r in intent_results) / ni,
                }

        return EvalSummary(
            total_questions=n,
            mean_recall_at_1=mean_r1,
            mean_recall_at_3=mean_r3,
            mean_recall_at_5=mean_r5,
            mean_mrr=mean_mrr,
            by_intent=by_intent,
            details=results,
        )

    def print_summary(self, summary: EvalSummary):
        """Print a formatted evaluation summary."""
        print("\n" + "=" * 60)
        print("TRPG Log RAG — 检索评测结果")
        print("=" * 60)
        print(f"问题总数: {summary.total_questions}")
        print(f"Recall@1:  {summary.mean_recall_at_1:.2%}")
        print(f"Recall@3:  {summary.mean_recall_at_3:.2%}")
        print(f"Recall@5:  {summary.mean_recall_at_5:.2%}")
        print(f"MRR:       {summary.mean_mrr:.4f}")
        print()
        print("按意图分类:")
        for intent, metrics in summary.by_intent.items():
            print(f"  {intent:12s} | n={metrics['count']} "
                  f"| R@5={metrics['recall_at_5']:.2%} "
                  f"| MRR={metrics['mrr']:.4f}")
        print()
        print("明细:")
        for r in summary.details:
            status = "HIT " if r.mrr > 0 else "MISS"
            print(f"  [{status}] {r.qa_id} | {r.question[:30]}... "
                  f"| MRR={r.mrr:.2f} | matched={r.matched_keywords}")
        print("=" * 60)
