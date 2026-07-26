# TRPG Log RAG · 跑团日志检索增强生成系统

基于 RAG（Retrieval-Augmented Generation）的 TRPG 跑团日志检索与问答系统。专为海豹骰等 TRPG 工具产出的日志数据设计，支持自然语言问答、场景检索、时序回顾。

## 项目架构

```
TRPG Log → 解析器 → 清洗 → 语义分块 → Embedding → ChromaDB → 检索 → LLM 生成回答
```

### 数据流

```
1. 数据摄入层      2. 预处理层         3. 索引层           4. 查询层
┌─────────────┐   ┌──────────────┐   ┌──────────────┐   ┌──────────────┐
│ 纯文本 log   │   │ 去除 OOC/噪音 │   │ bge-small-zh │   │ 语义检索      │
│ JSON log    │──→│ 骰点绑定行动  │──→│ ChromaDB     │──→│ 元数据过滤    │
│ 海豹骰导出   │   │ 场景语义分块  │   │ 双轨元数据   │   │ LLM 回答生成  │
└─────────────┘   └──────────────┘   └──────────────┘   └──────────────┘
```

## 核心特性

### 数据摄入
- 支持三种日志格式：纯文本、JSON、海豹骰导出
- 统一中间表示（LogEntry），所有格式先转为统一结构
- 自动检测格式，支持手动指定

### 预处理
- **OOC 过滤**：识别并过滤场外对话（可配置保留）
- **噪音清洗**：移除纯系统标记行（如 `===== 第X轮 =====`）
- **骰点绑定**：将骰点结果绑定到对应的行动消息，而非作为独立条目
- **语义分块**：按场景切换/战斗轮/长休等自然边界分块，而非固定长度
- **元数据标注**：每个块自动附上场景、轮次、参与者、事件类型、是否暗骰等元数据

### 索引
- **Embedding 模型**：BAAI/bge-small-zh-v1.5（轻量、中文优化、512 维）
- **向量数据库**：ChromaDB（cosine 相似度、HNSW 索引）
- **元数据字段**：session_id, scene, round, participants, event_type, is_hidden

### 检索
- 向量语义检索 + 元数据过滤
- 支持 session / scene / event_type 多维过滤
- 隐藏信息（暗骰）默认排除
- 上下文窗口扩展（检索结果的前后块作为补充上下文）

### 评测
- 10 条 QA 评测集，覆盖三种意图（检索型/时序型/推理型）
- 指标：Recall@1, Recall@3, Recall@5, MRR
- 按意图类型分组统计

## 快速开始

### 环境要求

| 依赖 | 最低版本 |
|------|---------|
| Python | >= 3.10 |
| pip | >= 22.0 |

### 安装

```bash
# 1. 进入项目目录
cd trpg-log-rag

# 2. （推荐）创建虚拟环境
python -m venv venv
source venv/bin/activate        # macOS / Linux
# venv\Scripts\activate         # Windows

# 3. 安装依赖
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 4. 配置环境变量
cp .env.example .env
# 编辑 .env 填入 LLM API Key（用于回答生成，检索功能不需要）
```

### 使用流程

```bash
# 1. 摄入日志数据（首次使用需要下载 embedding 模型，约 100MB）
python scripts/ingest.py                           # 使用内置示例数据
python scripts/ingest.py data/my_log.txt --session 2  # 摄入自己的日志

# 2. 查询
python scripts/query.py "警长在古宅门口发现了什么？"
python scripts/query.py "战斗是怎么开始的？" --top-k 10
python scripts/query.py "谁触发了陷阱？" --no-llm   # 仅看检索结果

# 3. 评测
python scripts/evaluate.py
python scripts/evaluate.py --top-k 10 --verbose
```

### 配置说明

编辑 `.env` 文件：

| 变量 | 说明 | 默认值 |
|------|------|--------|
| `EMBEDDING_MODEL` | Embedding 模型名 | `BAAI/bge-small-zh-v1.5` |
| `EMBEDDING_DEVICE` | 运行设备 | `cpu`（有 GPU 可改为 `cuda`） |
| `CHROMA_DB_PATH` | ChromaDB 存储路径 | `./data/chroma_db` |
| `LLM_API_KEY` | LLM API 密钥 | 无（回答生成功能需要） |
| `LLM_API_BASE` | LLM API 地址 | `https://api.deepseek.com/v1` |
| `LLM_MODEL` | LLM 模型名 | `deepseek-chat` |

> LLM 配置支持任意 OpenAI 兼容 API（DeepSeek / Moonshot / OpenAI / 本地 Ollama 等）。检索功能不依赖 LLM，只有回答生成功能需要。

## 目录结构

```
trpg-log-rag/
├── config.py                      # 全局配置
├── requirements.txt               # Python 依赖
├── .env.example                   # 环境变量模板
│
├── src/
│   ├── models.py                  # 数据模型 (LogEntry, Chunk, EventType)
│   │
│   ├── parsers/                   # 日志解析器
│   │   ├── text_parser.py         # 纯文本格式
│   │   ├── json_parser.py         # JSON 格式
│   │   └── seal_parser.py         # 海豹骰导出格式
│   │
│   ├── preprocessor/              # 预处理
│   │   ├── cleaner.py             # 清洗 (OOC过滤, 噪音去除, 骰点绑定)
│   │   └── chunker.py             # 语义分块 (场景/轮次边界检测)
│   │
│   ├── indexer/                   # 索引
│   │   ├── embedder.py            # Embedding 模型封装
│   │   └── vector_store.py        # ChromaDB 向量存储
│   │
│   ├── retriever/                 # 检索
│   │   └── retriever.py           # 向量检索 + 元数据过滤
│   │
│   └── generator/                 # 生成
│       └── answer.py              # LLM 回答生成 + 引用标注
│
├── eval/                          # 评测
│   ├── qa_dataset.py              # QA 评测数据集 (10题)
│   └── evaluator.py               # 评测器 (Recall@k, MRR)
│
├── scripts/                       # CLI 脚本
│   ├── ingest.py                  # 数据摄入
│   ├── query.py                   # 查询
│   └── evaluate.py                # 评测
│
└── data/
    └── sample_log.txt             # 示例 TRPG 日志 (克苏鲁题材)
```

## 技术选型理由

| 组件 | 选型 | 理由 |
|------|------|------|
| Embedding | BAAI/bge-small-zh-v1.5 | 轻量（~100MB）、中文优化、MTEB 中文排名靠前 |
| 向量数据库 | ChromaDB | 轻量纯 Python、无需独立服务、支持元数据过滤 |
| LLM | DeepSeek API | 性价比高、中文理解强、OpenAI 兼容接口 |
| 分块策略 | 语义分块（场景/轮次） | TRPG 日志有天然结构边界，优于固定长度分块 |

## V1 范围

V1 实现了完整的数据摄入 → 检索 → 生成 → 评测闭环，聚焦"检索型"查询。

### V2 规划（未实现）
- 意图分类器（retrieval / temporal / reasoning 三路检索策略）
- 时序检索（沿时间线扩展上下文）
- 推理检索（LLM 后处理推理）
- Reranking（bge-reranker 重排序）
- 记忆压缩 / 角色视角过滤

## 常见问题

**Q: 首次运行 ingest 很慢 / 报连接错误？**
首次运行需要从 HuggingFace 下载 embedding 模型（约 100MB），之后会缓存在本地。如果下载慢或连接超时，使用 HuggingFace 镜像：

```bash
# Linux / macOS
export HF_ENDPOINT=https://hf-mirror.com
python scripts/ingest.py

# Windows PowerShell
$env:HF_ENDPOINT="https://hf-mirror.com"
python scripts/ingest.py
```

也可以将此环境变量写入 `.env` 文件，在 `config.py` 中已自动加载。

**Q: 查询时提示 "LLM_API_KEY not configured"？**
检索功能不需要 API Key，但回答生成需要。在 `.env` 中配置 `LLM_API_KEY`，或使用 `--no-llm` 参数仅查看检索结果。

**Q: 如何重新摄入数据？**
使用 `--reset` 参数清空向量数据库后重新摄入：
```bash
python scripts/ingest.py --reset
```

**Q: 如何添加自己的 TRPG 日志？**
将日志文件放入 `data/` 目录，然后运行：
```bash
python scripts/ingest.py data/your_log.txt --session 2
```
支持纯文本（`[时间] 说话人: 内容`）、JSON、海豹骰导出三种格式。
