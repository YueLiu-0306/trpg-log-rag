"""Ingest script: parse → clean → chunk → embed → store.

Usage:
    python scripts/ingest.py                          # Ingest default sample log
    python scripts/ingest.py data/my_log.txt          # Ingest specific file
    python scripts/ingest.py data/log1.txt data/log2.json  # Ingest multiple files
    python scripts/ingest.py --format text data/log.txt     # Force format
    python scripts/ingest.py --session 2 data/log.txt       # Set session ID
    python scripts/ingest.py --reset                         # Clear DB before ingest
"""

import argparse
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from src.parsers.text_parser import parse_text_log
from src.parsers.json_parser import parse_json_log
from src.parsers.seal_parser import parse_seal_log
from src.preprocessor.cleaner import clean_entries
from src.preprocessor.chunker import chunk_entries
from src.indexer.vector_store import VectorStore


def detect_format(filepath: str) -> str:
    """Auto-detect log format from file extension and content."""
    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".json":
        return "json"
    if ext in (".txt", ".log"):
        # Check if it looks like a seal dice export
        with open(filepath, "r", encoding="utf-8") as f:
            first_line = f.readline()
        if first_line.strip().startswith("{"):
            return "json"
        # Check for seal dice timestamp format
        if any(kw in first_line for kw in ["海豹", "seal", "SeaDice"]):
            return "seal"
        # Check for seal dice date format (YYYY-MM-DD HH:MM:SS Sender)
        import re
        if re.match(r"\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\s+\S+", first_line):
            return "seal"
        return "text"
    return "text"


def parse_file(filepath: str, fmt: str, session_id: int):
    """Parse a log file with the specified format."""
    if fmt == "json":
        return parse_json_log(filepath, session_id)
    elif fmt == "seal":
        return parse_seal_log(filepath, session_id)
    else:
        return parse_text_log(filepath, session_id)


def main():
    parser = argparse.ArgumentParser(description="Ingest TRPG logs into the RAG system")
    parser.add_argument("files", nargs="*", default=["data/sample_log.txt"],
                        help="Log files to ingest (default: data/sample_log.txt)")
    parser.add_argument("--format", choices=["text", "json", "seal", "auto"],
                        default="auto", help="Log format (default: auto)")
    parser.add_argument("--session", type=int, default=1,
                        help="Session ID for this log (default: 1)")
    parser.add_argument("--reset", action="store_true",
                        help="Clear the vector store before ingesting")
    parser.add_argument("--keep-ooc", action="store_true",
                        help="Keep OOC messages (default: filter them out)")

    args = parser.parse_args()

    store = VectorStore()

    if args.reset:
        print("[Ingest] Clearing vector store...")
        store.reset()
        print("[Ingest] Vector store cleared.")

    total_chunks = 0

    for filepath in args.files:
        if not os.path.exists(filepath):
            print(f"[Ingest] Warning: File not found: {filepath}")
            continue

        print(f"\n[Ingest] Processing: {filepath}")

        # Determine format
        fmt = args.format
        if fmt == "auto":
            fmt = detect_format(filepath)
        print(f"  Format: {fmt} | Session: {args.session}")

        # 1. Parse
        entries = parse_file(filepath, fmt, args.session)
        print(f"  Parsed: {len(entries)} entries")

        # 2. Clean
        entries = clean_entries(entries, keep_ooc=args.keep_ooc)
        print(f"  Cleaned: {len(entries)} entries (OOC {'kept' if args.keep_ooc else 'filtered'})")

        # 3. Chunk
        chunks = chunk_entries(entries)
        print(f"  Chunked: {len(chunks)} chunks")

        # Print chunk summary
        for chunk in chunks:
            print(f"    {chunk.chunk_id} | scene={chunk.scene} "
                  f"type={chunk.event_type} participants={chunk.participants}")

        # 4. Embed & Store
        added = store.add_chunks(chunks)
        print(f"  Stored: {added} chunks")
        total_chunks += added

    print(f"\n[Ingest] Done! Total chunks in store: {store.count()}")


if __name__ == "__main__":
    main()
