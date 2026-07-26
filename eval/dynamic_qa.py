# -*- coding: utf-8 -*-
"""Dynamic evaluation: auto-generate QA pairs from ingested content using LLM.

Instead of hardcoded datasets, this module:
1. Analyzes the ingested chunks
2. Asks LLM to generate diverse QA pairs (retrieval/temporal/reasoning)
3. Uses the generated pairs to evaluate retrieval quality
"""

from typing import List, Dict, Any

import httpx
import json
import re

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

请严格按以下JSON格式输出，不要有任何其他内容，不要用markdown代码块包裹：
[
  {{"question": "问题内容", "intent": "retrieval", "gold_keywords": ["关键词1", "关键词2"]}},
  ...
]

以下是日志片段：

{chunks_text}"""


def _extract_json(content: str) -> list:
    """Robustly extract a JSON array from LLM response text.

    Handles common LLM output issues:
    - Markdown code fences (```json ... ```)
    - Extra text before/after the JSON
    - Double-escaped quote characters in keys
    - Nested JSON strings
    """
    # Strip markdown code fences
    content = re.sub(r'```(?:json)?\s*', '', content)
    content = re.sub(r'```\s*$', '', content, flags=re.MULTILINE)
    content = content.strip()

    # Try direct parse first
    try:
        result = json.loads(content)
        if isinstance(result, list):
            return result
        if isinstance(result, dict) and "qa" in result:
            return result["qa"]
    except json.JSONDecodeError:
        pass

    # Try to find a JSON array in the text
    json_match = re.search(r'\[[\s\S]*\]', content)
    if json_match:
        try:
            result = json.loads(json_match.group())
            if isinstance(result, list):
                return result
        except json.JSONDecodeError:
            # Try fixing common issues
            raw = json_match.group()
            # Fix double-escaped quotes: \\" -> "
            fixed = raw.replace('\\"', '"')
            try:
                result = json.loads(fixed)
                if isinstance(result, list):
                    return result
            except json.JSONDecodeError:
                pass

    # Last resort: try to find individual JSON objects
    objects = re.findall(r'\{[^{}]+\}', content)
    if objects:
        result = []
        for obj_str in objects:
            try:
                obj = json.loads(obj_str)
                result.append(obj)
            except json.JSONDecodeError:
                # Try fixing quotes
                fixed = obj_str.replace('\\"', '"')
                try:
                    obj = json.loads(fixed)
                    result.append(obj)
                except json.JSONDecodeError:
                    continue
        if result:
            return result

    raise ValueError(f"Could not parse JSON from LLM response: {content[:300]}...")


def _normalize_qa(qa: dict) -> dict:
    """Normalize a QA dict, handling keys with extra quotes."""
    # Build a clean dict by stripping extra quotes from keys
    clean = {}
    for k, v in qa.items():
        # Strip surrounding quotes, backslashes, spaces
        clean_key = k.strip().strip('"').strip("'").strip('\\').strip('"').strip()
        clean[clean_key] = v
    return clean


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
        async with httpx.AsyncClient(timeout=60.0) as client:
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
        print(f"[QA Gen] LLM response length: {len(content)} chars")

        # Robust JSON extraction
        qa_list = _extract_json(content)
        print(f"[QA Gen] Parsed {len(qa_list)} raw QA pairs")

        # Normalize each QA pair
        normalized = []
        for i, qa in enumerate(qa_list):
            if not isinstance(qa, dict):
                print(f"[QA Gen] Skipping non-dict item {i}: {type(qa)}")
                continue
            clean = _normalize_qa(qa)

            # Validate required fields
            if "question" not in clean:
                print(f"[QA Gen] Skipping item {i}, no 'question' key. Keys: {list(clean.keys())}")
                continue

            clean["id"] = f"auto-qa-{len(normalized)+1:02d}"
            if "intent" not in clean:
                clean["intent"] = "retrieval"
            if "gold_keywords" not in clean:
                clean["gold_keywords"] = []
            elif isinstance(clean["gold_keywords"], str):
                clean["gold_keywords"] = [clean["gold_keywords"]]

            normalized.append(clean)

        print(f"[QA Gen] {len(normalized)} valid QA pairs after normalization")

        if not normalized:
            print("[QA Gen] No valid QA pairs, using fallback")
            return _fallback_qa(chunks)

        return normalized[:num_questions]

    except Exception as e:
        print(f"[QA Gen] LLM generation failed: {e}, using fallback")
        return _fallback_qa(chunks)


def _fallback_qa(chunks: List[Dict[str, Any]]) -> list:
    """Generate simple QA pairs without LLM, based on chunk content."""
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
