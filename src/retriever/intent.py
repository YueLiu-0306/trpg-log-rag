"""Intent classifier: routes queries to different retrieval strategies.

Three intent types:
- retrieval: 查询具体事实 ("XX说过什么？" "XX的检定结果？")
- temporal: 查询事件发展过程 ("这件事怎么发生的？" "之后发生了什么？")
- reasoning: 需要推理关联 ("XX和这件事有关系吗？" "为什么XX这样做？")

Uses LLM few-shot classification (V2 can swap to a lightweight classifier).
"""

from typing import Optional
import httpx
import config


CLASSIFY_PROMPT = """判断用户问题的类型，只返回一个英文单词（retrieval、temporal 或 reasoning），不要返回其他内容。

类型说明：
- retrieval: 查询某个具体事实、数据或内容。如"XX说过什么话？""XX的检定结果是多少？""XX发现了什么？"
- temporal: 查询事件的发展过程、时间线或先后顺序。如"这件事是怎么发生的？""之后发生了什么？""整个过程是怎样的？"
- reasoning: 需要推理、关联或分析多个信息。如"XX和这件事有关系吗？""为什么XX会这样做？""XX和XX是怎么分工的？"

示例：
问题: "警长在古宅门口发现了什么？"
类型: retrieval

问题: "战斗是怎么开始的？"
类型: temporal

问题: "警长和医生是什么关系？"
类型: reasoning

问题: "医生的侦查检定结果是多少？"
类型: retrieval

问题: "整个调查过程是怎么发展的？"
类型: temporal

问题: "医生和警长在调查中是怎么分工的？"
类型: reasoning

问题: "{question}"
类型:"""


async def classify_intent(question: str) -> str:
    """Classify query intent using LLM few-shot.

    Args:
        question: User's natural language question.

    Returns:
        One of: "retrieval", "temporal", "reasoning"
    """
    if not config.LLM_API_KEY:
        # Fallback: keyword-based heuristic
        return _heuristic_classify(question)

    prompt = CLASSIFY_PROMPT.format(question=question)

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(
                f"{config.LLM_API_BASE}/chat/completions",
                headers={
                    "Authorization": f"Bearer {config.LLM_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": config.LLM_MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.0,
                    "max_tokens": 10,
                },
            )
            resp.raise_for_status()

        result = resp.json()["choices"][0]["message"]["content"].strip().lower()
        if "temporal" in result:
            return "temporal"
        if "reasoning" in result:
            return "reasoning"
        return "retrieval"

    except Exception:
        return _heuristic_classify(question)


def _heuristic_classify(question: str) -> str:
    """Fallback keyword-based intent classification."""
    temporal_keywords = ["怎么发生", "怎么发展", "过程", "之后", "先后", "开始", "整个", "怎样发生"]
    if any(kw in question for kw in temporal_keywords):
        return "temporal"
    reasoning_keywords = ["关系", "为什么", "怎么分工", "联系", "关联", "原因"]
    if any(kw in question for kw in reasoning_keywords):
        return "reasoning"
    return "retrieval"
