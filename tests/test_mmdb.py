import os
import time

from core.mmdb import backup_path, find_backup


def test_env_override(tmp_path, monkeypatch):
    monkeypatch.setenv("MM_BACKUP", str(tmp_path / "x.mmbak"))
    assert find_backup(tmp_path) == tmp_path / "x.mmbak"


def test_newest_wins(tmp_path, monkeypatch):
    monkeypatch.delenv("MM_BACKUP", raising=False)
    old, new = tmp_path / "a.mmbak", tmp_path / "b.mmbak"
    old.write_bytes(b""); new.write_bytes(b"")
    t = time.time()
    os.utime(old, (t - 100, t - 100)); os.utime(new, (t, t))
    assert find_backup(tmp_path) == new


def test_none_when_empty(tmp_path, monkeypatch):
    monkeypatch.delenv("MM_BACKUP", raising=False)
    assert find_backup(tmp_path) is None
    assert backup_path(tmp_path).name == "money_manager.mmbak"
