"""/cd directory autocomplete."""

from __future__ import annotations

import pytest

from voicecode.discord_app.commands import complete_dirs


@pytest.fixture
def tree(tmp_path):
    for name in ("VoiceCode", "voice-notes", "GitHub", ".config", "Zeta"):
        (tmp_path / name).mkdir()
    (tmp_path / "GitHub" / "CoachNowPlaying").mkdir()
    (tmp_path / "vault.txt").write_text("not a directory")
    return tmp_path


def test_empty_lists_subdirectories_and_parent(tree):
    assert complete_dirs(str(tree), "") == ["..", "GitHub", "voice-notes", "VoiceCode", "Zeta"]


def test_prefix_filters_case_insensitively(tree):
    assert complete_dirs(str(tree), "voi") == ["voice-notes", "VoiceCode"]


def test_files_are_never_suggested(tree):
    assert complete_dirs(str(tree), "vau") == []


def test_hidden_directories_need_a_dot(tree):
    assert ".config" not in complete_dirs(str(tree), "")
    assert complete_dirs(str(tree), ".c") == [".config"]


def test_nested_paths_keep_what_was_typed(tree):
    assert complete_dirs(str(tree), "GitHub/co") == ["GitHub/CoachNowPlaying"]


def test_absolute_paths(tree):
    assert complete_dirs("/nowhere", f"{tree}/Git") == [f"{tree}/GitHub"]


def test_home_paths(tree, monkeypatch):
    monkeypatch.setenv("HOME", str(tree))
    assert complete_dirs("/nowhere", "~/Git") == ["~/GitHub"]


def test_unreadable_parent_gives_nothing(tree):
    assert complete_dirs(str(tree), "missing/x") == []


def test_results_respect_discord_limits(tmp_path):
    for i in range(40):
        (tmp_path / f"d{i:02}").mkdir()
    (tmp_path / ("x" * 120)).mkdir()
    choices = complete_dirs(str(tmp_path), "")
    assert len(choices) == 25
    assert all(len(c) <= 100 for c in choices)
