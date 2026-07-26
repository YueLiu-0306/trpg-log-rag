"""Evaluation QA dataset for TRPG Log RAG.

Each QA item contains:
- question: Natural language question
- intent: Expected intent type (retrieval/temporal/reasoning)
- expected_keywords: Keywords that should appear in correct chunks
- expected_scene: Scene name where the answer can be found
- gold_chunk_keywords: Substrings that identify the correct chunk(s)

This dataset is used to compute:
- Recall@k: Did the retriever find the right chunk?
- MRR: How high was the correct chunk ranked?
- Answer quality: Did the LLM answer correctly? (manual or LLM-graded)
"""

QA_DATASET = [
    {
        "id": "qa-01",
        "question": "警长在古宅门口发现了什么？",
        "intent": "retrieval",
        "expected_keywords": ["门锁", "暗红色", "干涸", "液体", "血"],
        "expected_scene": "古宅大门",
        "gold_chunk_keywords": ["暗红色", "干涸", "门锁"],
    },
    {
        "id": "qa-02",
        "question": "医生的侦查检定结果是多少？",
        "intent": "retrieval",
        "expected_keywords": ["侦查", "检定", "1d100"],
        "expected_scene": "古宅大厅",
        "gold_chunk_keywords": ["医生", "侦查检定"],
    },
    {
        "id": "qa-03",
        "question": "战斗是怎么开始的？",
        "intent": "temporal",
        "expected_keywords": ["触手", "怪物", "出现", "袭击"],
        "expected_scene": "古宅地下室",
        "gold_chunk_keywords": ["触手", "怪物", "战斗"],
    },
    {
        "id": "qa-04",
        "question": "警长和医生是什么关系？",
        "intent": "reasoning",
        "expected_keywords": ["警长", "医生", "合作", "调查"],
        "expected_scene": None,
        "gold_chunk_keywords": ["警长", "医生"],
    },
    {
        "id": "qa-05",
        "question": "地下室里有什么异常？",
        "intent": "retrieval",
        "expected_keywords": ["祭坛", "符文", "血迹", "仪式"],
        "expected_scene": "古宅地下室",
        "gold_chunk_keywords": ["祭坛", "符文", "地下室"],
    },
    {
        "id": "qa-06",
        "question": "谁触发了陷阱？",
        "intent": "retrieval",
        "expected_keywords": ["陷阱", "触发", "踩"],
        "expected_scene": "古宅地下室",
        "gold_chunk_keywords": ["陷阱", "触发"],
    },
    {
        "id": "qa-07",
        "question": "警长的精神值发生了什么变化？",
        "intent": "retrieval",
        "expected_keywords": ["精神值", "SAN", "检定", "下降"],
        "expected_scene": "古宅地下室",
        "gold_chunk_keywords": ["精神值", "SAN", "理智"],
    },
    {
        "id": "qa-08",
        "question": "整个调查过程是怎么发展的？",
        "intent": "temporal",
        "expected_keywords": ["古宅", "调查", "发现", "战斗"],
        "expected_scene": None,
        "gold_chunk_keywords": ["古宅", "调查"],
    },
    {
        "id": "qa-09",
        "question": "GM 描述的古宅外观是什么样的？",
        "intent": "retrieval",
        "expected_keywords": ["古宅", "外观", "大门", "藤蔓"],
        "expected_scene": "古宅大门",
        "gold_chunk_keywords": ["古宅", "藤蔓", "大门"],
    },
    {
        "id": "qa-10",
        "question": "医生和警长在调查中是怎么分工的？",
        "intent": "reasoning",
        "expected_keywords": ["医生", "警长", "分工", "调查"],
        "expected_scene": None,
        "gold_chunk_keywords": ["医生", "警长"],
    },
]


def get_qa_dataset() -> list:
    """Return the full QA dataset."""
    return QA_DATASET
