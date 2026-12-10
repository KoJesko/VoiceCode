"""Find Claude Code's saved conversations, for /resume.

Claude Code writes each conversation to
`<config dir>/projects/<project key>/<session id>.jsonl`, where the project key is
the working directory with every character other than a letter or digit replaced by
"-" (/home/me/.local/x -> -home-me--local-x). `--resume <id>` only finds a
conversation from that same directory, so listings are always per directory.

Only file metadata and small slices of each file are read: transcripts reach
megabytes, and Discord gives autocomplete three seconds to answer.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

_SESSION_ID = re.compile(r"^[A-Za-z0-9-]{8,64}$")
_TAIL_BYTES = 256 * 1024
_HEAD_LINES = 80


@dataclass(frozen=True, slots=True)
class SavedConversation:
    session_id: str
    modified: float  # epoch seconds
    last_prompt: str


def projects_dir() -> Path:
    base = os.environ.get("CLAUDE_CONFIG_DIR") or "~/.claude"
    return Path(base).expanduser() / "projects"


def project_key(cwd: str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "-", cwd)


def is_session_id(value: str) -> bool:
    """Session ids become file names, so anything else is refused outright."""
    return bool(_SESSION_ID.match(value))


def list_conversations(cwd: str, limit: int = 25) -> list[SavedConversation]:
    """Saved conversations for `cwd`, most recently active first."""
    folder = projects_dir() / project_key(cwd)
    try:
        files = [p for p in folder.glob("*.jsonl") if is_session_id(p.stem)]
    except OSError:
        return []
    dated = []
    for path in files:
        try:
            dated.append((path.stat().st_mtime, path))
        except OSError:
            continue
    dated.sort(reverse=True)
    return [
        SavedConversation(path.stem, mtime, _last_prompt(path))
        for mtime, path in dated[:limit]
    ]


def find_conversation(cwd: str, session_id: str) -> SavedConversation | None:
    if not is_session_id(session_id):
        return None
    path = projects_dir() / project_key(cwd) / f"{session_id}.jsonl"
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return None
    return SavedConversation(session_id, mtime, _last_prompt(path))


# -- reading prompts -------------------------------------------------------------


def _last_prompt(path: Path) -> str:
    """The last thing the user typed or said, to tell conversations apart."""
    try:
        with path.open("rb") as handle:
            size = handle.seek(0, os.SEEK_END)
            handle.seek(max(0, size - _TAIL_BYTES))
            tail = handle.read().splitlines()
            if size > _TAIL_BYTES:
                tail = tail[1:]  # the first line is probably cut in half
            for raw in reversed(tail):
                prompt = _prompt_from_line(raw)
                if prompt:
                    return prompt
            # A long final turn can push every prompt out of the tail.
            handle.seek(0)
            for _ in range(_HEAD_LINES):
                raw = handle.readline()
                if not raw:
                    break
                prompt = _prompt_from_line(raw)
                if prompt:
                    return prompt
    except OSError:
        pass
    return ""


def _prompt_from_line(raw: bytes) -> str:
    try:
        entry = json.loads(raw)
    except ValueError:
        return ""
    if not isinstance(entry, dict) or entry.get("type") != "user":
        return ""
    if entry.get("isMeta") or entry.get("isSidechain") or entry.get("toolUseResult"):
        return ""
    content = (entry.get("message") or {}).get("content")
    if isinstance(content, list):  # typed prompts can arrive as text blocks
        content = " ".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    if not isinstance(content, str):
        return ""
    text = " ".join(content.split())
    # Slash-command echoes and harness notes are wrapped in tags; they aren't prompts.
    if not text or text.startswith("<"):
        return ""
    return text
