# -*- coding: utf-8 -*-
"""Generator V2: smarter answer generation with query expansion and multi-pass retrieval.

Improvements over V1:
1. Query expansion: LLM rewrites the query into multiple variants for better recall
2. Larger retrieval: searches top-10 instead of top-5
3. Comprehensive prompt: instructs LLM to synthesize across all retrieved chunks
4. Direct answer: no "I don't know" hedging when relevant content exists
"""

from typing import List, Dict, Any, Optional
import httpx
import config
from src.generator.personas import get_persona


SYSTEM_PROMPT = """你是一个TRPG（桌面角色扮演游戏）日志分析助手。
你的任务是仔细阅读所有提供的日志片段，像回放跑团过程一样理解事件的全貌，然后直接回答用户的问题。

规则：
1. 仔细阅读所有片段，综合多个片段的信息来回答
2. 回答要具体、完整，直接给出答案，不要说"根据片段"之类的废话
3. 如果涉及时间线，按事件发生顺序描述
4. 如果涉及角色关系，综合各片段中的互动来分析
5. 只有在所有片段中确实找不到任何相关信息时，才说"日志中未找到相关信息"
6. 引用角色说的话时用引号标注
7. 回答用中文，长度适中，不要过于简短"""


QUERY_EXPAND_PROMPT = """为了在跑团日志中检索到相关信息，请将用户的问题改写为3个不同的搜索查询。

要求：
- 每个查询聚焦不同的角度（人物、事件、场景）
- 用关键词形式，不要用完整句子
- 适合向量检索

用户问题：{question}

输出格式：每行一个查询，不要编号，不要其他内容。"""


def build_context(chunks: List[Dict[str, Any]]) -> str:
    """Format retrieved chunks into context, sorted by relevance then chronology."""
    if not chunks:
        return "(无相关日志片段)"

    # Sort: primary results by score, context chunks chronologically
    primary = [c for c in chunks if not c.get("is_context", False)]
    context = [c for c in chunks if c.get("is_context", False)]

    parts: List[str] = []
    all_chunks = primary + context

    for i, chunk in enumerate(all_chunks, 1):
        meta = chunk.get("metadata", {})
        header_parts = [f"[片段{i}"]

        if meta.get("scene"):
            header_parts.append(f"场景:{meta['scene']}")
        if meta.get("round_num") and int(meta.get("round_num", 0)) > 0:
            header_parts.append(f"第{meta['round_num']}轮")
        if meta.get("event_type"):
            header_parts.append(f"类型:{meta['event_type']}")
        if meta.get("participants"):
            parts_str = meta["participants"]
            header_parts.append(f"参与:{parts_str}")

        header = "|".join(header_parts) + "]"
        text = chunk.get("text", "")
        parts.append(f"{header}\n{text}")

    return "\n\n---\n\n".join(parts)


async def expand_query(question: str) -> List[str]:
    """Use LLM to expand a single query into multiple variants.

    Returns list of query strings (including the original).
    """
    if not config.LLM_API_KEY:
        return [question]

    prompt = QUERY_EXPAND_PROMPT.format(question=question)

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
                    "temperature": 0.3,
                    "max_tokens": 200,
                },
            )
            resp.raise_for_status()

        content = resp.json()["choices"][0]["message"]["content"].strip()
        queries = [q.strip() for q in content.split("\n") if q.strip()]
        # Always include original question
        queries.insert(0, question)
        return queries[:4]  # Max 4 queries

    except Exception:
        return [question]


def generate_answer(
    question: str,
    chunks: List[Dict[str, Any]],
    intent: str = "retrieval",
    persona_id: str = "default",
    api_key: str = None,
    api_base: str = None,
    model: str = None,
) -> Dict[str, str]:
    """Generate a comprehensive answer using LLM.

    Args:
        question: User's question.
        chunks: Retrieved chunk results.
        intent: Query intent (retrieval/temporal/reasoning).
        persona_id: Persona ID for role-playing answers ("default" = no persona).
        api_key, api_base, model: LLM config overrides.

    Returns:
        Dict with answer, context, error, persona_name.
    """
    api_key = api_key or config.LLM_API_KEY
    api_base = api_base or config.LLM_API_BASE
    model = model or config.LLM_MODEL

    context = build_context(chunks)

    if not api_key:
        return {
            "answer": "",
            "context": context,
            "error": "LLM_API_KEY not configured. Showing retrieval results only.",
            "persona_name": None,
        }

    # Select persona system prompt
    persona_name = None
    if persona_id and persona_id != "default":
        persona = get_persona(persona_id)
        system_prompt = persona["system_prompt"]
        persona_name = persona["name"]
    else:
        system_prompt = SYSTEM_PROMPT

    # Intent-specific instructions
    intent_hint = ""
    if intent == "temporal":
        intent_hint = "\n注意：这是一个关于事件发展过程的问题，请按时间顺序梳理事件经过，综合多个片段的信息。"
    elif intent == "reasoning":
        intent_hint = "\n注意：这是一个需要推理的问题，请综合多个片段中的信息进行分析和推断。"

    user_prompt = f"""以下是跑团日志的检索片段：

{context}

---

用户问题：{question}{intent_hint}

请仔细阅读所有片段，综合信息直接回答问题。"""

    try:
        with httpx.Client(timeout=90.0) as client:
            resp = client.post(
                f"{api_base}/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": 0.5,
                    "max_tokens": 4096,
                },
            )
            resp.raise_for_status()

        answer = resp.json()["choices"][0]["message"]["content"].strip()

        return {"answer": answer, "context": context, "error": None, "persona_name": persona_name}

    except httpx.HTTPStatusError as e:
        return {
            "answer": "",
            "context": context,
            "error": f"LLM API error: {e.response.status_code} - {e.response.text[:200]}",
        }
    except httpx.RequestError as e:
        return {
            "answer": "",
            "context": context,
            "error": f"Request failed: {str(e)}",
        }
