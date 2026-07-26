# -*- coding: utf-8 -*-
"""Evaluator V2: dynamic QA generation + retrieval evaluation.

Flow:
1. Get all chunks from store
2. Use LLM to auto-generate QA pairs based on actual content
3. Run retrieval for each question
4. Compute Recall@k and MRR
"""

from typing import List, Dict, Any
from dataclasses import dataclass, field
import asyncio

from src.retriever.retriever import Retriever


@dataclass
class EvalResult:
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
    total_questions: int
    mean_recall_at_1: float
    mean_recall_at_3: float
    mean_recall_at_5: float
    mean_mrr: float
    by_intent: Dict[str, Dict[str, float]] = field(default_factory=dict)
    details: List[EvalResult] = field(default_factory=list)
    qa_source: str = "auto"  # "auto" or "fallback"


class Evaluator:
    """Evaluate retrieval quality with auto-generated QA pairs."""

    def __init__(self, retriever: Retriever = None):
        self.retriever = retriever or Retriever()

    def _check_chunk_match(self, chunk_text: str, gold_keywords: List[str]) -> List[str]:
        return [kw for kw in gold_keywords if kw.lower() in chunk_text.lower()]

    def evaluate_single(self, qa: dict, top_k: int = 5) -> EvalResult:
        results = self.retriever.retrieve(qa["question"], top_k=top_k)
        gold_kws = qa.get("gold_chunk_keywords", qa.get("gold_keywords", []))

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
                if rank <= 1: recall_at_1 = 1.0
                if rank <= 3: recall_at_3 = 1.0
                if rank <= 5: recall_at_5 = 1.0

        top_text = results[0]["text"][:200] if results else ""

        return EvalResult(
            qa_id=qa.get("id", "?"),
            question=qa["question"],
            intent=qa.get("intent", "retrieval"),
            recall_at_1=recall_at_1,
            recall_at_3=recall_at_3,
            recall_at_5=recall_at_5,
            mrr=mrr,
            top_chunk_text=top_text,
            matched_keywords=matched,
        )

    def run(self, top_k: int = 5) -> EvalSummary:
        """Run evaluation with auto-generated QA.

        1. Get all chunks
        2. Auto-generate QA via LLM
        3. Evaluate retrieval
        """
        all_chunks = self.retriever.store.get_all()
        if not all_chunks:
            return EvalSummary(0, 0, 0, 0, 0)

        # Auto-generate QA
        print("[Eval] Generating QA pairs via LLM...")
        qa_dataset = asyncio.run(_generate_qa(all_chunks))
        qa_source = "auto" if qa_dataset and qa_dataset[0].get("id", "").startswith("auto") else "fallback"
        print(f"[Eval] Generated {len(qa_dataset)} QA pairs ({qa_source})")

        results: List[EvalResult] = []
        for qa in qa_dataset:
            print(f"  [{qa.get('id','?')}] {qa['question']}")
            result = self.evaluate_single(qa, top_k=top_k)
            results.append(result)
            status = "HIT" if result.mrr > 0 else "MISS"
            print(f"    -> {status} | MRR={result.mrr:.2f} | matched={result.matched_keywords}")

        n = len(results)
        if n == 0:
            return EvalSummary(0, 0, 0, 0, 0, qa_source=qa_source)

        mean_r1 = sum(r.recall_at_1 for r in results) / n
        mean_r3 = sum(r.recall_at_3 for r in results) / n
        mean_r5 = sum(r.recall_at_5 for r in results) / n
        mean_mrr = sum(r.mrr for r in results) / n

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
            qa_source=qa_source,
        )


async def _generate_qa(all_chunks: list) -> list:
    """Wrapper to call auto_generate_qa."""
    from eval.dynamic_qa import auto_generate_qa
    return await auto_generate_qa(all_chunks)
