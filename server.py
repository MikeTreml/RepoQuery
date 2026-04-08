"""
RepoQuery MCP Server
Search and read a private GitHub repository from AI agents.
"""

import base64
import json
import os
import re
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import httpx
from dotenv import load_dotenv
from fastmcp import FastMCP

load_dotenv()

GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")
GITHUB_REPO = os.getenv("GITHUB_REPO")
CACHE_TTL_HOURS = float(os.getenv("CACHE_TTL_HOURS", "24"))

BASE_URL = "https://api.github.com"

# Temp directory sits next to server.py
TEMP_DIR = Path(__file__).parent / "temp"
CACHE_DIR = TEMP_DIR / "cache"
LOG_FILE = TEMP_DIR / "access_log.jsonl"

mcp = FastMCP("RepoQuery")

# ---------------------------------------------------------------------------
# Client-side rate limiting
# Tracks recent call timestamps per bucket to avoid hitting GitHub's limits
# before the request is even sent.
# ---------------------------------------------------------------------------

# Search API: GitHub hard limit is 30 req/min. We cap at 25 to leave headroom.
# Contents API: no published hard number, ~80/min observed. We cap at 60.
_RATE_LIMITS = {
    "search":   {"max": 25, "window": 60},
    "contents": {"max": 60, "window": 60},
}
_rate_buckets: dict[str, deque] = {k: deque() for k in _RATE_LIMITS}


def _check_rate(bucket: str) -> str | None:
    """
    Returns None if the call is allowed, or an error string with seconds to wait.
    Prunes timestamps older than the window before checking.
    """
    cfg = _RATE_LIMITS[bucket]
    q = _rate_buckets[bucket]
    now = time.monotonic()
    # Drop timestamps outside the rolling window
    while q and now - q[0] > cfg["window"]:
        q.popleft()
    if len(q) >= cfg["max"]:
        wait = cfg["window"] - (now - q[0])
        return f"Error: Client rate limit reached ({cfg['max']} {bucket} calls/{cfg['window']}s). Wait {wait:.0f}s before retrying."
    q.append(now)
    return None


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _headers(text_match: bool = False) -> dict:
    accept = "application/vnd.github.text-match+json" if text_match else "application/vnd.github+json"
    return {
        "Authorization": f"Bearer {GITHUB_TOKEN}",
        "Accept": accept,
        "X-GitHub-Api-Version": "2022-11-28",
    }


def _http_error(response: httpx.Response, context: str = "") -> str:
    if response.status_code == 401:
        return "Error: Bad token or token expired. Check GITHUB_TOKEN in .env"
    if response.status_code in (403, 429):
        retry = response.headers.get("Retry-After")
        retry_msg = f" Retry after {retry}s." if retry else " Wait a moment and retry."
        return f"Error: Rate limited by GitHub.{retry_msg} (Search API: 30 req/min; Contents API: ~80 req/min per authenticated user.)"
    if response.status_code == 404:
        return f"Error: Not found (404){' — ' + context if context else ''}."
    return f"Error: GitHub API returned {response.status_code}: {response.text[:300]}"


def _log(tool: str, **kwargs):
    """Append one line to the access log."""
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    entry = {"ts": datetime.utcnow().isoformat(), "tool": tool, **kwargs}
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def _cache_path(repo_path: str) -> Path:
    """Map a repo file path to a local cache file path."""
    safe = repo_path.lstrip("/").replace("\\", "/")
    return CACHE_DIR / safe


def _cache_load(repo_path: str) -> str | None:
    """Return cached file content if it exists and is fresh, else None."""
    p = _cache_path(repo_path)
    if not p.exists():
        return None
    age_hours = (time.time() - p.stat().st_mtime) / 3600
    if age_hours > CACHE_TTL_HOURS:
        return None
    return p.read_text(encoding="utf-8", errors="replace")


def _cache_save(repo_path: str, content: str):
    """Write content to cache."""
    p = _cache_path(repo_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")


def _fetch_file(repo_path: str) -> tuple[str, bool, str | None]:
    """
    Download a file from GitHub, using cache when available.
    Returns (content, cache_hit, error_message).
    """
    cached = _cache_load(repo_path)
    if cached is not None:
        return cached, True, None

    err = _check_rate("contents")
    if err:
        return "", False, err

    try:
        with httpx.Client() as client:
            r = client.get(
                f"{BASE_URL}/repos/{GITHUB_REPO}/contents/{repo_path}",
                headers=_headers(),
            )
        if r.status_code == 404:
            return "", False, f"Path not found: {repo_path}"
        if r.status_code != 200:
            return "", False, _http_error(r, context=repo_path)
        data = r.json()
        if isinstance(data, list):
            return "", False, f"'{repo_path}' is a directory — use list_directory instead."
        if data.get("encoding") != "base64":
            return "", False, f"Unexpected encoding from GitHub: {data.get('encoding')}"
        content = base64.b64decode(data["content"]).decode("utf-8", errors="replace")
        _cache_save(repo_path, content)
        return content, False, None
    except httpx.RequestError as e:
        return "", False, f"GitHub API unreachable: {e}"


def _minify(text: str) -> str:
    """
    Light minification: strip trailing whitespace per line and
    collapse runs of 3+ blank lines down to one blank line.
    """
    lines = [line.rstrip() for line in text.splitlines()]
    result = []
    blank_run = 0
    for line in lines:
        if line == "":
            blank_run += 1
            if blank_run <= 1:
                result.append(line)
        else:
            blank_run = 0
            result.append(line)
    return "\n".join(result)


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

@mcp.tool()
def get_help() -> str:
    """
    Returns a guide on all RepoQuery tools — what they do, when to use them,
    and the recommended patterns for efficient repo navigation.
    Call this first if you are unfamiliar with RepoQuery or need a refresher.
    No API calls are made. No rate limit cost.
    """
    return f"""
RepoQuery — GitHub Repo Search MCP Server
Connected repo: {GITHUB_REPO}

════════════════════════════════════════
TOOLS AT A GLANCE
════════════════════════════════════════

get_help()
  This tool. Free, no API call. Call anytime.

get_repo_info()
  Basic repo metadata: name, description, default branch, size, language.
  Use to: verify connection, confirm which repo is attached.
  Rate bucket: none (lightweight metadata endpoint).

search_files(name_pattern, max_results=30)
  Find files by filename or partial filename. Returns paths only, no content.
  Use to: locate where a class/table/form is defined.
  Example: search_files("LedgerJournal") → list of matching .cs paths
  Rate bucket: SEARCH (25 calls/60s — use sparingly).

search_code(query, max_results=20, file_extension=None)
  Full-text code search across the repo. Returns paths + short snippets.
  Use to: find usages of a method, symbol, or string across all files.
  Example: search_code("SysTestCase", file_extension="cs")
  Rate bucket: SEARCH (25 calls/60s — use sparingly).
  Note: GitHub indexes new/updated repos over a few hours. Search may return
        0 results briefly after large pushes.

list_directory(path="", max_results=50)
  List files and subfolders at a path. Returns names, paths, types only.
  Use to: browse structure, discover what's in a module folder.
  Example: list_directory("AxClass/GeneralLedger")
  Rate bucket: CONTENTS (60 calls/60s).

get_file(path, max_chars=8000, minify=False)
  Read a file's content, truncated at max_chars with a notice if cut short.
  Use to: inspect a small/medium file, read the top of a large file.
  Note: truncation is approximate (cuts at char boundary, not line boundary).
        Prefer get_file_around_term for targeted reads of large files.
  Rate bucket: CONTENTS (60 calls/60s). Cache hit = free (no API call).

get_file_around_term(path, term, context_lines=60, minify=False)
  Reads only the lines around every occurrence of a term in a file.
  Use to: find a method, see where a variable is used, targeted inspection.
  Example: get_file_around_term("AxClass/GL/BigClass.cs", "doPost")
  Returns: line range header + surrounding lines for each match.
  Most token-efficient way to read a large file when you know what to look for.
  Rate bucket: CONTENTS (60 calls/60s). Cache hit = free.

get_file_chunk(path, chunk_index=0, lines_per_chunk=150, minify=False)
  Read a large file in fixed-size chunks by index (0-based).
  Use to: page through a file when get_file_around_term isn't enough.
  Response includes total_chunks so you know how many passes are needed.
  Example: get_file_chunk("BigClass.cs", chunk_index=2, lines_per_chunk=150)
  Rate bucket: CONTENTS (60 calls/60s). Cache hit = free after first fetch.

════════════════════════════════════════
DECISION PATTERNS
════════════════════════════════════════

Finding a file by name:
  → search_files("ClassName")
  → get_file(path)

Finding where a symbol/method is used:
  → search_code("methodName")
  → get_file_around_term(path, "methodName")

Browsing a module:
  → list_directory("AxClass/ModuleName")
  → get_file(chosen_path)

Reading a large file:
  → get_file_around_term(path, known_term)   ← try this first
  → get_file_chunk(path, chunk_index=0)      ← only if you need full content

════════════════════════════════════════
RATE LIMITS
════════════════════════════════════════

Two buckets, tracked client-side (server refuses before hitting GitHub):

  SEARCH   — 25 calls per 60 seconds  (search_code, search_files)
  CONTENTS — 60 calls per 60 seconds  (list_directory, get_file, get_file_around_term, get_file_chunk)

Cache hits (files already fetched this session) cost nothing — no API call made.
If you get a "Wait Xs" error, pause and retry after that many seconds.
Avoid retrying in a tight loop — each retry resets the cooldown.

minify=True on any file-reading tool strips trailing whitespace and collapses
blank lines (~15-25% smaller output). Useful for large files to save tokens.

════════════════════════════════════════
FILE STRUCTURE OF THIS REPO
════════════════════════════════════════

This is a Dynamics 365 Finance & Operations (X++) codebase.
Files use .cs extension for GitHub syntax highlighting but contain X++ code.

  AxClass/          Business logic classes, ATL tests
  AxTable/          Database table definitions
  AxForm/           UI form definitions
  AxQuery/          AOT query definitions
  AxView/           SQL view definitions
  AxDataEntityView/ OData data entities
  AxMap/            Field mappings

Each directory is subdivided by module (e.g. AxClass/GeneralLedger/).
ATL test classes are prefixed with ATL or Atl.
Country-specific code uses suffixes: _BR, _IN, _RU, _MX, etc.
"""


@mcp.tool()
def get_repo_info() -> dict:
    """
    Returns basic metadata about the configured GitHub repository.
    Use this to verify your token works and confirm which repo is connected.
    """
    _log("get_repo_info")
    try:
        with httpx.Client() as client:
            r = client.get(f"{BASE_URL}/repos/{GITHUB_REPO}", headers=_headers())
        if r.status_code != 200:
            return {"error": _http_error(r)}
        d = r.json()
        return {
            "name": d.get("full_name"),
            "description": d.get("description"),
            "default_branch": d.get("default_branch"),
            "size_kb": d.get("size"),
            "language": d.get("language"),
            "topics": d.get("topics", []),
            "private": d.get("private"),
        }
    except httpx.RequestError as e:
        return {"error": f"GitHub API unreachable: {e}"}


@mcp.tool()
def search_code(query: str, max_results: int = 20, file_extension: str = None) -> list:
    """
    Search for code inside the repository. Returns matching file paths and snippets.

    query: text or symbol to search for, e.g. 'SysTestCase' or 'doPost'
    max_results: number of results (capped at 30, GitHub API limit). Default 20.
    file_extension: optional file type filter, e.g. 'cs' for X++ files.
    """
    max_results = min(max_results, 30)
    q = f"{query} repo:{GITHUB_REPO}"
    if file_extension:
        q += f" extension:{file_extension}"
    _log("search_code", query=query, max_results=max_results, file_extension=file_extension)
    err = _check_rate("search")
    if err:
        return [{"error": err}]
    try:
        with httpx.Client() as client:
            r = client.get(
                f"{BASE_URL}/search/code",
                params={"q": q, "per_page": max_results},
                headers=_headers(text_match=True),
            )
        if r.status_code != 200:
            return [{"error": _http_error(r, context=f"searching '{query}'")}]
        items = r.json().get("items", [])
        results = []
        for item in items[:max_results]:
            snippets = [m.get("fragment", "").strip() for m in item.get("text_matches", [])]
            results.append({
                "path": item["path"],
                "url": item["html_url"],
                "snippets": snippets[:2],
            })
        return results
    except httpx.RequestError as e:
        return [{"error": f"GitHub API unreachable: {e}"}]


@mcp.tool()
def search_files(name_pattern: str, max_results: int = 30) -> list:
    """
    Search for files by filename or partial filename. Returns paths only (no content).
    Useful for finding where a class or table is defined.

    name_pattern: filename or partial name, e.g. 'LedgerJournal' or 'ATLVendor'
    max_results: capped at 30 (GitHub API limit). Default 30.
    """
    max_results = min(max_results, 30)
    q = f"filename:{name_pattern} repo:{GITHUB_REPO}"
    _log("search_files", name_pattern=name_pattern, max_results=max_results)
    err = _check_rate("search")
    if err:
        return [{"error": err}]
    try:
        with httpx.Client() as client:
            r = client.get(
                f"{BASE_URL}/search/code",
                params={"q": q, "per_page": max_results},
                headers=_headers(),
            )
        if r.status_code != 200:
            return [{"error": _http_error(r, context=f"filename search '{name_pattern}'")}]
        items = r.json().get("items", [])
        return [{"path": item["path"], "url": item["html_url"]} for item in items[:max_results]]
    except httpx.RequestError as e:
        return [{"error": f"GitHub API unreachable: {e}"}]


@mcp.tool()
def list_directory(path: str = "", max_results: int = 50) -> list:
    """
    List files and subdirectories at a path in the repository.

    path: directory path, e.g. 'AxClass/GeneralLedger'. Leave empty for the repo root.
    max_results: capped at 200. Default 50.
    """
    max_results = min(max_results, 200)
    _log("list_directory", path=path, max_results=max_results)
    err = _check_rate("contents")
    if err:
        return [{"error": err}]
    try:
        with httpx.Client() as client:
            r = client.get(
                f"{BASE_URL}/repos/{GITHUB_REPO}/contents/{path}",
                headers=_headers(),
            )
        if r.status_code == 404:
            return [{"error": f"Path not found: {path or '/'}"}]
        if r.status_code != 200:
            return [{"error": _http_error(r, context=path)}]
        data = r.json()
        if not isinstance(data, list):
            return [{"error": f"'{path}' is a file — use get_file instead."}]
        return [
            {"name": item["name"], "path": item["path"], "type": item["type"]}
            for item in data[:max_results]
        ]
    except httpx.RequestError as e:
        return [{"error": f"GitHub API unreachable: {e}"}]


@mcp.tool()
def get_file(path: str, max_chars: int = 8000, minify: bool = False) -> dict:
    """
    Fetch the full content of a file from the repository.
    Content is truncated at max_chars with a notice if the file is larger.
    Prefer get_file_around_term when you have a specific symbol to focus on.

    path: file path, e.g. 'AxClass/GeneralLedger/LedgerJournalEngine.cs'
    max_chars: truncate content to this many characters. Default 8000.
    minify: if True, strips trailing whitespace and collapses blank lines (~15-25% smaller).
    """
    content, cache_hit, error = _fetch_file(path)
    _log("get_file", path=path, max_chars=max_chars, minify=minify, cache_hit=cache_hit)
    if error:
        return {"error": error}
    if minify:
        content = _minify(content)
    total = len(content)
    truncated = total > max_chars
    return {
        "path": path,
        "cache_hit": cache_hit,
        "total_chars": total,
        "content": content[:max_chars] + (f"\n[truncated — {total} chars total]" if truncated else ""),
    }


@mcp.tool()
def get_file_around_term(
    path: str,
    term: str,
    context_lines: int = 60,
    minify: bool = False,
) -> dict:
    """
    Fetch only the lines around every occurrence of a search term in a file.
    Much more token-efficient than get_file for targeted lookups.

    path: file path, e.g. 'AxClass/GeneralLedger/LedgerJournalEngine.cs'
    term: the text to find, e.g. 'doPost' or 'SysTestCase'
    context_lines: lines to include before and after each match. Default 60.
    minify: if True, strips trailing whitespace and collapses blank lines.
    """
    content, cache_hit, error = _fetch_file(path)
    _log("get_file_around_term", path=path, term=term, context_lines=context_lines,
         minify=minify, cache_hit=cache_hit)
    if error:
        return {"error": error}

    if minify:
        content = _minify(content)

    lines = content.splitlines()
    total_lines = len(lines)

    # Find all lines containing the term (case-insensitive)
    hit_indices = [i for i, line in enumerate(lines) if term.lower() in line.lower()]

    if not hit_indices:
        return {
            "path": path,
            "cache_hit": cache_hit,
            "total_lines": total_lines,
            "matches": 0,
            "content": f"Term '{term}' not found in {path}.",
        }

    # Merge overlapping windows
    windows = []
    for idx in hit_indices:
        start = max(0, idx - context_lines)
        end = min(total_lines, idx + context_lines + 1)
        if windows and start <= windows[-1][1]:
            windows[-1] = (windows[-1][0], end)
        else:
            windows.append((start, end))

    sections = []
    for start, end in windows:
        header = f"--- lines {start + 1}–{end} of {total_lines} ---"
        sections.append(header + "\n" + "\n".join(lines[start:end]))

    return {
        "path": path,
        "cache_hit": cache_hit,
        "total_lines": total_lines,
        "matches": len(hit_indices),
        "match_lines": [i + 1 for i in hit_indices],
        "content": "\n\n".join(sections),
    }


@mcp.tool()
def get_file_chunk(path: str, chunk_index: int = 0, lines_per_chunk: int = 150, minify: bool = False) -> dict:
    """
    Read a large file in fixed-size chunks. Use when you need to page through a file
    or when get_file_around_term isn't sufficient.

    path: file path, e.g. 'AxClass/GeneralLedger/LedgerJournalEngine.cs'
    chunk_index: which chunk to return, zero-based. Default 0 (the first chunk).
    lines_per_chunk: lines per chunk. Default 150.
    minify: if True, strips trailing whitespace and collapses blank lines.

    The response includes total_chunks so you know how many chunks exist.
    """
    content, cache_hit, error = _fetch_file(path)
    _log("get_file_chunk", path=path, chunk_index=chunk_index,
         lines_per_chunk=lines_per_chunk, minify=minify, cache_hit=cache_hit)
    if error:
        return {"error": error}

    if minify:
        content = _minify(content)

    lines = content.splitlines()
    total_lines = len(lines)
    total_chunks = max(1, -(-total_lines // lines_per_chunk))  # ceiling division

    if chunk_index < 0 or chunk_index >= total_chunks:
        return {
            "error": f"chunk_index {chunk_index} out of range. File has {total_chunks} chunk(s) (0–{total_chunks - 1})."
        }

    start = chunk_index * lines_per_chunk
    end = min(total_lines, start + lines_per_chunk)
    chunk_lines = lines[start:end]

    return {
        "path": path,
        "cache_hit": cache_hit,
        "chunk_index": chunk_index,
        "total_chunks": total_chunks,
        "total_lines": total_lines,
        "line_range": f"{start + 1}–{end}",
        "content": "\n".join(chunk_lines),
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    if not GITHUB_TOKEN:
        raise RuntimeError("GITHUB_TOKEN not set. Copy .env.example to .env and fill it in.")
    if not GITHUB_REPO:
        raise RuntimeError("GITHUB_REPO not set. Copy .env.example to .env and fill it in.")
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    mcp.run()
