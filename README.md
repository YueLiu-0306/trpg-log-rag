# TRPG Log RAG · 跑团日志智能检索系统

基于 RAG（Retrieval-Augmented Generation）的 TRPG 跑团日志检索与问答系统。支持上传日志文件、自动意图分类、多策略检索、AI 回答生成和检索评测。

## 快速开始（三步搞定）

### 第一步：安装

```bash
# Windows 用户直接双击运行：
install.bat

# 或手动安装：
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 第二步：配置（可选）

```bash
# 复制环境变量模板
cp .env.example .env   # Windows: copy .env.example .env
```

编辑 `.env`，填入 LLM API Key（用于 AI 回答生成，不填也能用，只是不生成回答）：

```env
LLM_API_KEY=你的API密钥
LLM_API_BASE=https://api.deepseek.com/v1
LLM_MODEL=deepseek-chat
```

### 第三步：启动

```bash
# Windows 用户直接双击运行：
run.bat

# 或手动启动：
python app.py
```

浏览器会自动打开 `http://localhost:8000`，也可以手动访问。

> 首次运行需要下载 embedding 模型（约 100MB），如果下载慢，设置 HuggingFace 镜像：
> ```bash
> # Linux / macOS
> export HF_ENDPOINT=https://hf-mirror.com
> # Windows PowerShell
> $env:HF_ENDPOINT="https://hf-mirror.com"
> ```

## 使用方式

### 1. 加载数据
- 点击「加载示例数据」使用内置的克苏鲁跑团日志
- 或拖拽你自己的日志文件到上传区域（支持 .txt / .json）

### 2. 提问
- 在输入框输入问题，或点击快速问题按钮
- 系统会自动判断问题类型（事实检索 / 时序回顾 / 推理分析），选择对应的检索策略

### 3. 查看结果
- AI 回答（需配置 LLM API Key）
- 检索片段（含相似度评分、场景元数据、上下文扩展）

### 4. 运行评测
- 点击「运行评测」查看检索质量指标（Recall@k, MRR）

## 系统架构

```
日志文件 → 解析 → 清洗 → 语义分块 → Embedding → ChromaDB
                                                    ↓
用户提问 → 意图分类 → 多策略检索 → LLM 回答生成 → 前端展示
```

### 意图分类与多策略检索

| 意图类型 | 描述 | 检索策略 |
|---------|------|---------|
| 事实检索 (retrieval) | 查询具体事实、数据 | 向量语义检索 top-k |
| 时序回顾 (temporal) | 查询事件发展过程 | 语义定位 + 时间线上下文扩展 |
| 推理分析 (reasoning) | 需要推理关联 | 扩大检索范围 + LLM 推理 |

### 数据处理流程

| 阶段 | 功能 |
|------|------|
| 解析 | 纯文本 / JSON / 海豹骰导出三种格式自动识别 |
| 清洗 | OOC 过滤、系统噪音去除、骰点结果绑定到行动消息 |
| 分块 | 按场景切换 / 战斗轮 / 长休等自然边界语义分块 |
| 索引 | bge-small-zh-v1.5 embedding + ChromaDB 向量存储 |
| 检索 | 向量检索 + 元数据过滤 + 上下文窗口扩展 |
| 生成 | LLM 基于检索片段生成回答，标注来源 |

## 技术栈

| 组件 | 选型 | 理由 |
|------|------|------|
| Embedding | BAAI/bge-small-zh-v1.5 | 轻量、中文优化、512 维 |
| 向量数据库 | ChromaDB | 纯 Python、无需独立服务 |
| 后端 | FastAPI + Uvicorn | 轻量、异步支持、自动文档 |
| 前端 | Vue 3 + Tailwind CSS (CDN) | 零构建、单文件、暗色主题 |
| LLM | OpenAI 兼容 API | 支持 DeepSeek / Moonshot / OpenAI / Ollama |

## LLM 配置

编辑 `.env` 文件即可切换 LLM：

| 变量 | 说明 | 默认值 |
|------|------|--------|
| `LLM_API_KEY` | API 密钥 | 无 |
| `LLM_API_BASE` | API 地址 | `https://api.deepseek.com/v1` |
| `LLM_MODEL` | 模型名 | `deepseek-chat` |

### 常见配置

**DeepSeek**: `API_BASE=https://api.deepseek.com/v1` · `MODEL=deepseek-chat`  
**OpenAI**: `API_BASE=https://api.openai.com/v1` · `MODEL=gpt-4o-mini`  
**Moonshot**: `API_BASE=https://api.moonshot.cn/v1` · `MODEL=moonshot-v1-8k`  
**本地 Ollama**: `API_BASE=http://localhost:11434/v1` · `MODEL=qwen2.5:7b` · `API_KEY=ollama`

## 目录结构

```
trpg-log-rag/
├── app.py                    # 一体化 FastAPI 应用（后端 + 前端服务）
├── config.py                 # 全局配置
├── requirements.txt          # Python 依赖
├── .env.example              # 环境变量模板
├── install.bat               # Windows 一键安装
├── run.bat                   # Windows 一键启动
│
├── static/
│   └── index.html            # 前端页面（Vue 3 + Tailwind，单文件）
│
├── src/
│   ├── models.py             # 数据模型 (LogEntry, Chunk, EventType)
│   ├── parsers/              # 日志解析器 (text/json/seal)
│   ├── preprocessor/         # 清洗 + 语义分块
│   ├── indexer/              # Embedding + ChromaDB
│   ├── retriever/            # 检索器 + 意图分类
│   └── generator/            # LLM 回答生成
│
├── eval/                     # 评测 (QA 数据集 + 评测器)
├── scripts/                  # CLI 脚本 (ingest/query/evaluate)
└── data/
    └── sample_log.txt        # 示例日志 (克苏鲁题材)
```

## 评测结果

内置 10 题 QA 评测集，覆盖三种意图：

| 指标 | 值 |
|------|-----|
| Recall@1 | 70% |
| Recall@3 | 90% |
| Recall@5 | 90% |
| MRR | 0.80 |

## 常见问题

**Q: 首次启动很慢 / 报连接错误？**  
首次需下载 embedding 模型（~100MB）。设置镜像：`$env:HF_ENDPOINT="https://hf-mirror.com"`（PowerShell）

**Q: AI 回答不出现？**  
检查 `.env` 中 `LLM_API_KEY` 是否正确填写。不配置也能用，只是不生成 AI 回答，检索功能正常。

**Q: 如何用自己的日志？**  
拖拽 .txt 或 .json 文件到上传区域。纯文本格式为 `[时间] 说话人: 内容`，每行一条。

**Q: 如何重新加载数据？**  
点击垃圾桶图标清空数据，再重新上传。
