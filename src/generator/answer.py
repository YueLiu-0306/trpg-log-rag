"""Generator: uses LLM to generate answers from retrieved chunks.

Takes retrieved chunks + user question → formats prompt → calls LLM → returns answer with citations.

The prompt is designed for TRPG context:
- Include scene/round metadata for grounding
- Force the LLM to cite which chunk each claim comes from
- If retrieved context is insufficient, say "日志中未找到相关信息"
"""

from typing import List, Dict, Any, Optional

import httpx

import config


SYSTEM_PROMPT = """你是一个 TRPG（桌面角色扮演游戏）日志检索助手。
根据检索到的游戏日志片段回答用户的问题。

规则：
1. 只基于提供的日志片段回答，不要编造内容
2. 引用来源时标注 [场景名] 或 [角色名]
3. 如果日志片段中没有相关信息，回答"在已有日志中未找到相关信息"
4. 保持简洁，直接回答问题"""


def build_context(chunks: List[Dict[str, Any]]) -> str:
    """Format retrieved chunks into a context string for the LLM prompt.

    Each chunk is formatted with its metadata header for grounding.
    """
    if not chunks:
        return "(无相关日志片段)"

    parts: List[str] = []
    for i, chunk in enumerate(chunks, 1):
        meta = chunk.get("metadata", {})
        header_parts = [f"[片段{i}"]

        if meta.get("scene"):
            header_parts.append(f"场景:{meta['scene']}")
        if meta.get("round_num"):
            header_parts.append(f"第{meta['round_num']}轮")
        if meta.get("event_type"):
            header_parts.append(f"类型:{meta['event_type']}")
        if meta.get("participants"):
            header_parts.append(f"参与:{meta['participants']}")

        header = "|".join(header_parts) + "]"
        text = chunk.get("text", "")
        parts.append(f"{header}\n{text}")

    return "\n\n---\n\n".join(parts)


def generate_answer(
    question: str,
    chunks: List[Dict[str, Any]],
    api_key: str = None,
    api_base: str = None,
    model: str = None,
) -> Dict[str, str]:
    """Generate an answer using LLM based on retrieved chunks.

    Args:
        question: User's question.
        chunks: Retrieved chunk results from Retriever.
        api_key: LLM API key (defaults to config).
        api_base: LLM API base URL (defaults to config).
        model: LLM model name (defaults to config).

    Returns:
        Dict with:
            answer: The generated answer text.
            context: The formatted context string.
            error: Error message if failed, None otherwise.
    """
    api_key = api_key or config.LLM_API_KEY
    api_base = api_base or config.LLM_API_BASE
    model = model or config.LLM_MODEL

    context = build_context(chunks)

    if not api_key:
        return {
            "answer": "",
            "context": context,
            "error": "LLM_API_KEY not configured. Set it in .env file.",
        }

    user_prompt = f"""检索到的日志片段：

{context}

---

用户问题：{question}

请根据上述日志片段回答问题。"""

    try:
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(
                f"{api_base}/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": 0.3,
                    "max_tokens": 800,
                },
            )
            resp.raise_for_status()

        data = resp.json()
        answer = data["choices"][0]["message"]["content"].strip()

        return {
            "answer": answer,
            "context": context,
            "error": None,
        }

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
