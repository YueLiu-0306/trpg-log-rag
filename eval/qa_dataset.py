# -*- coding: utf-8 -*-
"""Evaluation QA datasets for TRPG Log RAG.

Multiple datasets are provided for different logs.
The evaluator auto-selects the matching dataset based on content.
"""

# --- Dataset 1: Sample log (克苏鲁题材) ---
QA_DATASET_SAMPLE = [
    {
        "id": "qa-01",
        "question": "警长在古宅门口发现了什么？",
        "intent": "retrieval",
        "gold_chunk_keywords": ["暗红色", "干涸", "门锁"],
    },
    {
        "id": "qa-02",
        "question": "医生的侦查检定结果是多少？",
        "intent": "retrieval",
        "gold_chunk_keywords": ["医生", "侦查检定"],
    },
    {
        "id": "qa-03",
        "question": "战斗是怎么开始的？",
        "intent": "temporal",
        "gold_chunk_keywords": ["触手", "怪物", "战斗"],
    },
    {
        "id": "qa-04",
        "question": "警长和医生是什么关系？",
        "intent": "reasoning",
        "gold_chunk_keywords": ["警长", "医生"],
    },
    {
        "id": "qa-05",
        "question": "地下室里有什么异常？",
        "intent": "retrieval",
        "gold_chunk_keywords": ["祭坛", "符文", "地下室"],
    },
    {
        "id": "qa-06",
        "question": "警长的精神值发生了什么变化？",
        "intent": "retrieval",
        "gold_chunk_keywords": ["精神值", "SAN", "理智"],
    },
    {
        "id": "qa-07",
        "question": "整个调查过程是怎么发展的？",
        "intent": "temporal",
        "gold_chunk_keywords": ["古宅", "调查"],
    },
    {
        "id": "qa-08",
        "question": "GM描述的古宅外观是什么样的？",
        "intent": "retrieval",
        "gold_chunk_keywords": ["古宅", "藤蔓", "大门"],
    },
    {
        "id": "qa-09",
        "question": "医生和警长在调查中是怎么分工的？",
        "intent": "reasoning",
        "gold_chunk_keywords": ["医生", "警长"],
    },
    {
        "id": "qa-10",
        "question": "邪教徒是怎么被击败的？",
        "intent": "temporal",
        "gold_chunk_keywords": ["大成功", "射击", "头部"],
    },
]


# --- Dataset 2: 铅毒之果 (用户实际日志) ---
QA_DATASET_QIANDU = [
    {
        "id": "qa-01",
        "question": "旅行团的车子出了什么问题？",
        "intent": "retrieval",
        "gold_chunk_keywords": ["发动机", "油量表", "汽油"],
    },
    {
        "id": "qa-02",
        "question": "休曼的机械维修检定结果是多少？",
        "intent": "retrieval",
        "gold_chunk_keywords": ["机械维修", "D100=5"],
    },
    {
        "id": "qa-03",
        "question": "米切尔发现油箱变成了什么？",
        "intent": "retrieval",
        "gold_chunk_keywords": ["油箱", "水箱"],
    },
    {
        "id": "qa-04",
        "question": "他们是怎么进入宅邸的？",
        "intent": "temporal",
        "gold_chunk_keywords": ["敲门", "大门没有锁", "进来"],
    },
    {
        "id": "qa-05",
        "question": "起居室里有什么异常？",
        "intent": "retrieval",
        "gold_chunk_keywords": ["画像", "梯子", "水晶灯"],
    },
    {
        "id": "qa-06",
        "question": "管家叫什么名字？",
        "intent": "retrieval",
        "gold_chunk_keywords": ["杰里迈亚", "林伍德"],
    },
    {
        "id": "qa-07",
        "question": "礼拜室里有什么？",
        "intent": "retrieval",
        "gold_chunk_keywords": ["祭坛", "香炉", "礼拜"],
    },
    {
        "id": "qa-08",
        "question": "女鬼是怎么被驱逐的？",
        "intent": "temporal",
        "gold_chunk_keywords": ["女鬼", "驱逐", "战斗"],
    },
    {
        "id": "qa-09",
        "question": "维罗妮卡在战斗后说了什么？",
        "intent": "retrieval",
        "gold_chunk_keywords": ["维罗妮卡", "感谢", "噩梦"],
    },
    {
        "id": "qa-10",
        "question": "米切尔在战斗结束后做了什么？",
        "intent": "retrieval",
        "gold_chunk_keywords": ["报酬", "手杖"],
    },
    {
        "id": "qa-11",
        "question": "颜宇和米切尔是什么关系？",
        "intent": "reasoning",
        "gold_chunk_keywords": ["颜宇", "米切尔"],
    },
    {
        "id": "qa-12",
        "question": "整个故事是怎么发展的？",
        "intent": "temporal",
        "gold_chunk_keywords": ["宅邸", "礼拜室"],
    },
    {
        "id": "qa-13",
        "question": "卧室里有什么东西？",
        "intent": "retrieval",
        "gold_chunk_keywords": ["四柱大床", "壁炉", "黄铜钟"],
    },
    {
        "id": "qa-14",
        "question": "林秋在团队中扮演什么角色？",
        "intent": "reasoning",
        "gold_chunk_keywords": ["林秋", "手电筒"],
    },
    {
        "id": "qa-15",
        "question": "休曼在战斗中受了什么伤？",
        "intent": "retrieval",
        "gold_chunk_keywords": ["肋骨", "胳膊", "包扎"],
    },
]


def get_qa_dataset(all_chunks_text: str = "") -> list:
    """Auto-select the matching QA dataset based on ingested content.

    Args:
        all_chunks_text: Concatenated text of all chunks in the store.
                        If empty, returns the sample dataset.

    Returns:
        List of QA items.
    """
    if not all_chunks_text:
        return QA_DATASET_SAMPLE

    # Check which dataset matches
    qiandu_keywords = ["米切尔", "休曼", "颜宇", "铅毒", "宅邸", "杰里迈亚"]
    sample_keywords = ["警长", "医生", "古宅", "祭坛", "邪教徒"]

    qiandu_matches = sum(1 for kw in qiandu_keywords if kw in all_chunks_text)
    sample_matches = sum(1 for kw in sample_keywords if kw in all_chunks_text)

    if qiandu_matches > sample_matches:
        return QA_DATASET_QIANDU
    return QA_DATASET_SAMPLE
