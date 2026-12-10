"""/resume: finding saved conversations and resuming one."""

from __future__ import annotations

import json
import os

import pytest

from voicecode.bridge.base import BridgeError
from voicecode.bridge.conversations import (
    find_conversation,
    list_conversations,
    project_key,
)
from voicecode.bridge.headless import HeadlessBridge
from voicecode.discord_app.commands import conversation_label

A = "11111111-1111-1111-1111-111111111111"
B = "22222222-2222-2222-2222-222222222222"


def user(text, **extra):
    return {"type": "user", "message": {"role": "user", "content": text}, **extra}


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A fake Claude config dir with a project folder for tmp_path/'proj'."""
    config = tmp_path / "claude"
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(config))
    proj = tmp_path / "proj"
    proj.mkdir()
    folder = config / "projects" / project_key(str(proj))
    folder.mkdir(parents=True)

    def save(session_id, lines, mtime):
        path = folder / f"{session_id}.jsonl"
        path.write_text("".join(json.dumps(line) + "\n" for line in lines))
        os.utime(path, (mtime, mtime))
        return path

    return proj, folder, save


def test_project_key_matches_claude_code():
    assert project_key("/home/me/VoiceCode") == "-home-me-VoiceCode"
    assert project_key("/home/me/.local/x_y") == "-home-me--local-x-y"


def test_newest_conversation_first_labelled_by_its_last_prompt(home):
    proj, _, save = home
    save(A, [user("Testing"), user("fix the sink")], 1000)
    save(B, [user("Hello"), user("add a cd command"),
             user([{"type": "tool_result", "content": "ok"}], toolUseResult={"x": 1}),
             {"type": "assistant", "message": {"content": "done"}}], 2000)

    found = list_conversations(str(proj))

    assert [c.session_id for c in found] == [B, A]
    assert found[0].last_prompt == "add a cd command", "tool results are not prompts"
    assert found[1].last_prompt == "fix the sink"


def test_harness_notes_and_meta_lines_are_skipped(home):
    proj, _, save = home
    save(A, [user("real prompt"), user("<command-name>/clear</command-name>"),
             user("caveat", isMeta=True)], 1000)
    assert list_conversations(str(proj))[0].last_prompt == "real prompt"


def test_text_block_prompts_are_read(home):
    proj, _, save = home
    save(A, [user([{"type": "text", "text": "typed   in\nblocks"}])], 1000)
    assert list_conversations(str(proj))[0].last_prompt == "typed in blocks"


def test_prompt_found_even_when_a_huge_final_turn_fills_the_tail(home):
    proj, _, save = home
    filler = {"type": "assistant", "message": {"content": "x" * 400_000}}
    save(A, [user("the only prompt"), filler], 1000)
    assert list_conversations(str(proj))[0].last_prompt == "the only prompt"


def test_other_directories_and_odd_files_are_ignored(home, tmp_path):
    proj, folder, save = home
    save(A, [user("here")], 1000)
    (folder / "not a session.jsonl").write_text("{}\n")
    (folder / "notes.txt").write_text("x")
    assert [c.session_id for c in list_conversations(str(proj))] == [A]
    assert list_conversations(str(tmp_path / "elsewhere")) == []


def test_find_refuses_ids_that_could_escape_the_folder(home):
    proj, _, save = home
    save(A, [user("x")], 1000)
    assert find_conversation(str(proj), A) is not None
    assert find_conversation(str(proj), "../../etc/passwd") is None
    assert find_conversation(str(proj), B) is None


# -- the bridge ---------------------------------------------------------------


def test_resume_without_an_id_picks_the_latest(home):
    proj, _, save = home
    save(A, [user("old")], 1000)
    save(B, [user("new")], 2000)
    bridge = HeadlessBridge(cwd=str(proj))
    bridge._one_shot_tools.add("Bash")

    found = bridge.resume()

    assert found.session_id == B
    argv = bridge._build_argv("hi")
    assert argv[argv.index("--resume") + 1] == B
    assert "--allowedTools" not in argv, "an approval leaked into another conversation"


def test_resume_a_chosen_conversation(home):
    proj, _, save = home
    save(A, [user("old")], 1000)
    save(B, [user("new")], 2000)
    bridge = HeadlessBridge(cwd=str(proj))
    assert bridge.resume(A).session_id == A
    assert bridge._session_id == A


@pytest.mark.parametrize("bad", ["../x/../y", "nope", B])
def test_resume_refuses_unknown_or_malformed_ids(home, bad):
    proj, _, save = home
    save(A, [user("x")], 1000)
    bridge = HeadlessBridge(cwd=str(proj))
    bridge.resume(A)
    with pytest.raises(BridgeError):
        bridge.resume(bad)
    assert bridge._session_id == A, "a refused resume changed the conversation"


def test_resume_with_nothing_saved(home):
    proj, _, _ = home
    with pytest.raises(BridgeError, match="no saved conversations"):
        HeadlessBridge(cwd=str(proj)).resume()


async def test_resume_refused_while_a_turn_runs(home):
    proj, _, save = home
    save(A, [user("x")], 1000)
    bridge = HeadlessBridge(cwd=str(proj))
    async with bridge._lock:
        with pytest.raises(BridgeError, match="turn is running"):
            bridge.resume()


# -- labels -------------------------------------------------------------------


def test_labels_fit_discord_and_say_when(home):
    proj, _, save = home
    save(A, [user("word " * 50)], 1000)
    convo = list_conversations(str(proj))[0]
    label = conversation_label(convo, now=1000 + 12 * 60)
    assert label.startswith("12 min ago · word word")
    assert len(label) <= 100 and label.endswith("…")
