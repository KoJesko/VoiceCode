"""Keep the test suite away from the real configuration.

`Settings()` reads `.env` from the working directory and the process environment by
default. Under pytest that is the developer's live config, secrets included (and the
bot's own environment when tests run inside the service). Every test gets neither:
tests that need an env file pass one explicitly via `ConfigStore(env_file=...)`.
"""

from __future__ import annotations

import pytest

from voicecode.config import Settings


@pytest.fixture(autouse=True)
def _isolate_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
