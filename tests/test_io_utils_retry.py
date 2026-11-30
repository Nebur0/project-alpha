"""Rinomina atomica con nuovi tentativi (file occupato su Windows)."""

import pytest

from project_alpha import io_utils


def test_write_retries_when_target_is_busy(tmp_path, monkeypatch) -> None:
    real_replace = io_utils.os.replace
    calls = {"n": 0}

    def flaky(source, target):
        calls["n"] += 1
        if calls["n"] < 3:
            raise PermissionError("[WinError 5] Accesso negato")
        real_replace(source, target)

    monkeypatch.setattr(io_utils.os, "replace", flaky)
    monkeypatch.setattr(io_utils, "REPLACE_DELAY_SECONDS", 0)

    path = io_utils.write_text_atomic(tmp_path / "news.json", "[]")

    assert path.read_text(encoding="utf-8") == "[]"
    assert calls["n"] == 3


def test_write_gives_up_after_the_last_attempt(tmp_path, monkeypatch) -> None:
    def always_busy(source, target):
        raise PermissionError("occupato")

    monkeypatch.setattr(io_utils.os, "replace", always_busy)
    monkeypatch.setattr(io_utils, "REPLACE_DELAY_SECONDS", 0)

    with pytest.raises(PermissionError):
        io_utils.write_text_atomic(tmp_path / "news.json", "[]")
    assert not list(tmp_path.glob("*.tmp"))
