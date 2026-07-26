# -*- coding: utf-8 -*-
"""Encoding detector utility for reading log files.

Windows systems often save text files in GBK/ANSI encoding,
while the codebase expects UTF-8. This module auto-detects
the file encoding and returns the content as UTF-8.
"""

import os


def read_file_text(filepath: str) -> str:
    """Read a file with automatic encoding detection.

    Tries UTF-8 first, then GBK, then chardet detection.

    Args:
        filepath: Path to the text file.

    Returns:
        File content as a decoded string.
    """
    # Read raw bytes
    with open(filepath, "rb") as f:
        raw = f.read()

    # Try UTF-8 first (with BOM)
    if raw[:3] == b'\xef\xbb\xbf':
        return raw[3:].decode("utf-8")

    # Try UTF-8 strict
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        pass

    # Try GBK (common on Windows Chinese systems)
    try:
        return raw.decode("gbk")
    except UnicodeDecodeError:
        pass

    # Try GB18030 (superset of GBK)
    try:
        return raw.decode("gb18030")
    except UnicodeDecodeError:
        pass

    # Fallback: use chardet if available
    try:
        import chardet
        detected = chardet.detect(raw)
        encoding = detected.get("encoding", "utf-8")
        return raw.decode(encoding, errors="replace")
    except ImportError:
        pass

    # Last resort: UTF-8 with replacement
    return raw.decode("utf-8", errors="replace")


def write_lines_to_file(filepath: str, lines: list, encoding: str = "utf-8"):
    """Write lines to a file with specified encoding."""
    with open(filepath, "w", encoding=encoding) as f:
        for line in lines:
            f.write(line + "\n")
