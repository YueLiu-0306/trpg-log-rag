# -*- coding: utf-8 -*-
"""TRPG Log RAG - FastAPI App

启动后自动打开浏览器，提供完整的 Web 界面：
1. 上传日志文件（拖拽 / 点击）
2. 自动解析、清洗、分块、索引
3. 输入问题，自动意图分类 → 多策略检索 → LLM 回答
4. 查看检索片段和评测结果
"""

import os
import sys
import json
import asyncio
import tempfile
from pathlib import Path
from typing import Optional

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import config
from src.parsers.text_parser import parse_text_log
from src.parsers.json_parser import parse_json_log
from src.parsers.seal_parser import parse_seal_log
from src.parsers.docx_parser import parse_docx_log
from src.preprocessor.cleaner import clean_entries
from src.preprocessor.chunker import chunk_entries
from src.indexer.vector_store import VectorStore
from src.indexer.embedder import get_embedder
from src.retriever.retriever import Retriever
from src.retriever.intent import classify_intent
from src.generator.answer import generate_answer, expand_query
from src.generator.personas import get_persona_list

app = FastAPI(title="TRPG Log RAG")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- State ---
_store: Optional[VectorStore] = None
_retriever: Optional[Retriever] = None
_ingest_stats: dict = {"total_entries": 0, "total_chunks": 0, "sessions": []}


def get_store() -> VectorStore:
    global _store
    if _store is None:
        _store = VectorStore()
    return _store


def get_retriever() -> Retriever:
    global _retriever
    if _retriever is None:
        _retriever = Retriever(store=get_store())
    return _retriever


def detect_format(filename: str) -> str:
    ext = Path(filename).suffix.lower()
    if ext == ".json":
        return "json"
    if ext == ".docx":
        return "docx"
    return "text"


def parse_file(filepath: str, fmt: str, session_id: int):
    if fmt == "json":
        return parse_json_log(filepath, session_id)
    elif fmt == "seal":
        return parse_seal_log(filepath, session_id)
    elif fmt == "docx":
        return parse_docx_log(filepath, session_id)
    else:
        return parse_text_log(filepath, session_id)


# --- Routes ---

@app.get("/api/health")
async def health():
    store = get_store()
    return {
        "status": "ok",
        "chunks_in_store": store.count(),
        "stats": _ingest_stats,
        "llm_configured": bool(config.LLM_API_KEY),
        "llm_model": config.LLM_MODEL,
    }


@app.post("/api/ingest")
async def ingest_file(file: UploadFile = File(...), session_id: int = Form(1)):
    """Upload and ingest a log file."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty file")

    # Save to temp file
    with tempfile.NamedTemporaryFile(
        mode="wb", suffix=Path(file.filename).suffix, delete=False
    ) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    try:
        fmt = detect_format(file.filename)
        entries = parse_file(tmp_path, fmt, session_id)
        cleaned = clean_entries(entries, keep_ooc=False)
        chunks = chunk_entries(cleaned)

        if not chunks:
            raise HTTPException(status_code=400, detail="No valid chunks produced from this file")

        store = get_store()
        store.reset()  # Clear previous data to avoid mixing
        added = store.add_chunks(chunks)

        # Reset stats for new file
        _ingest_stats["total_entries"] = len(cleaned)
        _ingest_stats["total_chunks"] = added
        _ingest_stats["sessions"] = [session_id]
        # Reset retriever to pick up new store state
        global _retriever
        _retriever = None

        return {
            "success": True,
            "filename": file.filename,
            "entries_parsed": len(entries),
            "entries_after_clean": len(cleaned),
            "chunks_created": len(chunks),
            "chunks_stored": added,
            "total_in_store": store.count(),
            "chunks_preview": [
                {
                    "chunk_id": c.chunk_id,
                    "scene": c.scene,
                    "event_type": c.event_type,
                    "participants": c.participants,
                    "round": c.round_num,
                    "text_preview": c.text[:120] + "...",
                }
                for c in chunks
            ],
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        os.unlink(tmp_path)


@app.post("/api/ingest-sample")
async def ingest_sample():
    """Ingest the built-in sample log."""
    sample_path = os.path.join(os.path.dirname(__file__), "data", "sample_log.txt")
    if not os.path.exists(sample_path):
        raise HTTPException(status_code=404, detail="Sample log not found")

    entries = parse_text_log(sample_path, session_id=1)
    cleaned = clean_entries(entries, keep_ooc=False)
    chunks = chunk_entries(cleaned)

    store = get_store()
    store.reset()  # Clear previous data
    added = store.add_chunks(chunks)

    _ingest_stats["total_entries"] = len(cleaned)
    _ingest_stats["total_chunks"] = added
    _ingest_stats["sessions"] = [1]

    return {
        "success": True,
        "filename": "sample_log.txt",
        "entries_parsed": len(entries),
        "entries_after_clean": len(cleaned),
        "chunks_created": len(chunks),
        "chunks_stored": added,
        "total_in_store": store.count(),
        "chunks_preview": [
            {
                "chunk_id": c.chunk_id,
                "scene": c.scene,
                "event_type": c.event_type,
                "participants": c.participants,
                "round": c.round_num,
                "text_preview": c.text[:120] + "...",
            }
            for c in chunks
        ],
    }


@app.post("/api/reset")
async def reset_store():
    """Clear all ingested data."""
    store = get_store()
    store.reset()
    _ingest_stats["total_entries"] = 0
    _ingest_stats["total_chunks"] = 0
    _ingest_stats["sessions"] = []
    return {"success": True, "message": "Store cleared"}


class QueryRequest(BaseModel):
    question: str
    top_k: int = 8
    use_llm: bool = True
    context_window: int = 1
    persona_id: str = "default"


@app.get("/api/personas")
async def list_personas():
    """List all available personas."""
    return {"personas": get_persona_list()}

@app.post("/api/query")
async def query(req: QueryRequest):
    """Query the RAG system with automatic intent classification."""
    store = get_store()
    if store.count() == 0:
        raise HTTPException(status_code=400, detail="No data ingested yet. Upload a log file first.")

    retriever = get_retriever()

    # 1. Classify intent
    intent = await classify_intent(req.question)

    # 2. Query expansion: LLM rewrites query into multiple variants
    expanded_queries = await expand_query(req.question)

    # 3. Multi-query retrieval: search with each variant, merge & deduplicate
    all_results = []
    seen_ids = set()

    for q in expanded_queries:
        hits = retriever.retrieve(
            query=q,
            top_k=req.top_k,
            exclude_hidden=True,
        )
        for hit in hits:
            cid = hit.get("chunk_id", "")
            if cid not in seen_ids:
                seen_ids.add(cid)
                all_results.append(hit)

    # Sort by score descending
    all_results.sort(key=lambda x: x.get("score", 0), reverse=True)

    # 4. Intent-specific post-processing
    if intent == "temporal":
        # For temporal queries, add neighboring chunks as context
        primary = all_results[:req.top_k]
        expanded = retriever.retrieve_with_context(
            query=req.question,
            top_k=min(req.top_k, 5),
            context_window=req.context_window,
            exclude_hidden=True,
        )
        # Merge expanded results
        for hit in expanded:
            cid = hit.get("chunk_id", "")
            if cid not in seen_ids:
                seen_ids.add(cid)
                all_results.append(hit)
        results = all_results[:req.top_k + 4]
    elif intent == "reasoning":
        # For reasoning, give LLM more context
        results = all_results[:min(req.top_k + 4, 12)]
    else:
        results = all_results[:req.top_k + 2]

    # 3. Generate answer (if LLM configured and requested)
    answer_result = None
    if req.use_llm and config.LLM_API_KEY:
        answer_result = generate_answer(req.question, results, intent=intent, persona_id=req.persona_id)
    elif req.use_llm and not config.LLM_API_KEY:
        answer_result = {
            "answer": "",
            "error": "LLM_API_KEY not configured. Showing retrieval results only.",
        }
    else:
        answer_result = {"answer": "", "error": None}

    return {
        "question": req.question,
        "intent": intent,
        "results": [
            {
                "chunk_id": r.get("chunk_id", ""),
                "text": r.get("text", ""),
                "score": round(r.get("score", 0), 4),
                "is_context": r.get("is_context", False),
                "metadata": r.get("metadata", {}),
            }
            for r in results
        ],
        "answer": answer_result.get("answer", ""),
        "error": answer_result.get("error"),
        "persona_name": answer_result.get("persona_name"),
        "total_chunks_searched": store.count(),
    }


@app.post("/api/evaluate")
async def evaluate():
    """Run evaluation with auto-generated QA pairs."""
    from eval.evaluator import Evaluator

    store = get_store()
    if store.count() == 0:
        raise HTTPException(status_code=400, detail="No data ingested yet.")

    try:
        evaluator = Evaluator(retriever=get_retriever())
        summary = await evaluator.run(top_k=8)
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Evaluation failed: {str(e)}")

    return {
        "total_questions": summary.total_questions,
        "recall_at_1": round(summary.mean_recall_at_1, 4),
        "recall_at_3": round(summary.mean_recall_at_3, 4),
        "recall_at_5": round(summary.mean_recall_at_5, 4),
        "mrr": round(summary.mean_mrr, 4),
        "qa_source": summary.qa_source,
        "by_intent": {
            intent: {
                "count": m["count"],
                "recall_at_5": round(m["recall_at_5"], 4),
                "mrr": round(m["mrr"], 4),
            }
            for intent, m in summary.by_intent.items()
        },
        "details": [
            {
                "qa_id": r.qa_id,
                "question": r.question,
                "intent": r.intent,
                "recall_at_5": r.recall_at_5,
                "mrr": round(r.mrr, 4),
                "matched_keywords": r.matched_keywords,
                "hit": r.mrr > 0,
            }
            for r in summary.details
        ],
    }


# --- Serve frontend ---
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")

@app.get("/", response_class=HTMLResponse)
async def index():
    html_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(html_path):
        with open(html_path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    return "<h1>Static file not found</h1>"


if __name__ == "__main__":
    import uvicorn
    import webbrowser
    import threading

    port = int(os.getenv("PORT", 8000))

    # Auto-open browser
    def open_browser():
        import time
        time.sleep(1.5)
        webbrowser.open(f"http://localhost:{port}")

    threading.Thread(target=open_browser, daemon=True).start()

    print(f"\n{'='*50}")
    print(f"  TRPG Log RAG — 服务已启动")
    print(f"  浏览器访问: http://localhost:{port}")
    print(f"  按 Ctrl+C 停止")
    print(f"{'='*50}\n")

    uvicorn.run(app, host="0.0.0.0", port=port)
