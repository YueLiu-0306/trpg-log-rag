# -*- coding: utf-8 -*-
"""Dynamic evaluation: auto-generate QA pairs from ingested content using LLM.

Instead of hardcoded datasets, this module:
1. Analyzes the ingested chunks
2. Asks LLM to generate diverse QA pairs (retrieval/temporal/reasoning)
3. Uses the generated pairs to evaluate retrieval quality
"""

from typing import List, Dict, Any

import httpx
import config


GENERATE_QA_PROMPT = """你是一个TRPG跑团日志分析专家。请根据以下跑团日志片段，生成15个问答对用于评测检索系统。

要求：
1. 问题必须能从日志片段中找到答案
2. 覆盖三种类型：
   - retrieval（事实检索）：查询具体事实，如"XX说了什么""XX发现了什么"
   - temporal（时序回顾）：查询事件发展过程，如"XX是怎么发生的""事情的经过"
   - reasoning（推理分析）：需要关联多个信息，如"XX和XX的关系""XX为什么这么做"
3. 问题要自然，像真实用户会问的
4. 为每个问题提供gold_keywords：答案所在片段中应该出现的关键词（2-4个词）
5. 每种类型各5个问题

请严格按以下JSON格式输出，不要有其他内容：
[
  {"question": "问题内容", "intent": "retrieval", "gold_keywords": ["关键词1", "关键词2"]},
  ...
]

以下是日志片段：

{chunks_text}"""


async def auto_generate_qa(chunks: List[Dict[str, Any]], num_questions: int = 15) -> list:
    """Auto-generate QA pairs from ingested chunks using LLM.

    Args:
        chunks: All chunks in the vector store.
        num_questions: Number of QA pairs to generate.

    Returns:
        List of QA dicts with question, intent, gold_keywords.
    """
    if not config.LLM_API_KEY:
        return _fallback_qa(chunks)

    # Prepare chunks text (truncate to fit context)
    chunks_text = "\n\n---\n\n".join([
        f"[片段{i+1} | 场景:{c.get('metadata',{}).get('scene','?')}]\n{c.get('text','')[:500]}"
        for i, c in enumerate(chunks[:15])
    ])

    prompt = GENERATE_QA_PROMPT.format(chunks_text=chunks_text)

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                f"{config.LLM_API_BASE}/chat/completions",
                headers={
                    "Authorization": f"Bearer {config.LLM_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": config.LLM_MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.7,
                    "max_tokens": 2000,
                },
            )
            resp.raise_for_status()

        content = resp.json()["choices"][0]["message"]["content"].strip()

        # Extract JSON from response
        import json
        import re
        json_match = re.search(r'\[.*\]', content, re.DOTALL)
        if json_match:
            qa_list = json.loads(json_match.group())
        else:
            qa_list = json.loads(content)

        # Assign IDs
        for i, qa in enumerate(qa_list):
            qa["id"] = f"auto-qa-{i+1:02d}"
            if "intent" not in qa:
                qa["intent"] = "retrieval"
            if "gold_keywords" not in qa:
                qa["gold_keywords"] = []

        return qa_list[:num_questions]

    except Exception as e:
        print(f"[QA Gen] LLM generation failed: {e}, using fallback")
        return _fallback_qa(chunks)


def _fallback_qa(chunks: List[Dict[str, Any]]) -> list:
    """Generate simple QA pairs without LLM, based on chunk content."""
    import re

    qa_list = []
    for i, chunk in enumerate(chunks[:10]):
        text = chunk.get("text", "")
        meta = chunk.get("metadata", {})
        scene = meta.get("scene", "未知场景")

        # Extract a speaker name
        speaker_match = re.match(r'(.+?):', text)
        speaker = speaker_match.group(1) if speaker_match else "某人"

        # Create a retrieval question
        qa_list.append({
            "id": f"fallback-qa-{i+1:02d}",
            "question": f"在{scene}中发生了什么？",
            "intent": "retrieval",
            "gold_keywords": [scene, speaker],
        })

    return qa_list
