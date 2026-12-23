"""The pre-commit privacy guard blocks data files and personal patterns (values are never printed)."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("guard", ROOT / "scripts" / "check_private_data.py")
guard = importlib.util.module_from_spec(spec); spec.loader.exec_module(guard)


def _scan(tmp_path, name, content, manifest=frozenset()):
    p = tmp_path / name
    p.write_bytes(content if isinstance(content, bytes) else content.encode())
    return guard.scan_file(p, set(manifest))


def test_blocks_data_and_secret_files(tmp_path):
    assert _scan(tmp_path, "backup.mmbak", b"x")
    assert _scan(tmp_path, ".env", "KEY=1")
    assert _scan(tmp_path, "token.json", "{}")
    assert _scan(tmp_path, "statement.csv", "Date,Amount\n")


def test_blocks_everything_under_data(tmp_path, monkeypatch):
    import subprocess
    monkeypatch.setattr(guard, "ROOT", tmp_path)
    (tmp_path / "data" / "golden").mkdir(parents=True)
    (tmp_path / "data" / "golden" / "train.jsonl").write_text('{"category": "Movies"}')
    assert guard.scan_file(tmp_path / "data" / "golden" / "train.jsonl", set())
    repo = Path(__file__).resolve().parent.parent
    if (repo / ".git").exists():
        for f in ("data/memory.json", "data/golden/train.jsonl", "data/rulebook.json"):
            assert subprocess.run(["git", "check-ignore", "-q", f], cwd=repo).returncode == 0, f


def test_blocks_personal_patterns(tmp_path):
    assert "card-like number" in _scan(tmp_path, "a.py", "n = '4111" + "111111111111'")
    assert "personal email address" in _scan(tmp_path, "b.py", "to = 'jane.doe" + "@gmail.com'")
    assert "masked card number" in _scan(tmp_path, "c.py", "'4532" + "XXXXXX1234'")
    assert "mobile number" in _scan(tmp_path, "d.py", "'98" + "45012345'")


def test_allows_placeholders_and_manifest(tmp_path):
    assert _scan(tmp_path, ".env.example", "GMAIL_USER=your@gmail.com") == []
    assert _scan(tmp_path, "e.py", "x = 'user@example.com'; tail = '0000XXXXXX0000'; m = '9000000000'") == []
    import hashlib
    body = b"Date,Amount\n01/06/2024,1\n"
    assert _scan(tmp_path, "f.csv", body, {hashlib.sha256(body).hexdigest()}) == []


def test_binary_file_does_not_crash(tmp_path):
    assert _scan(tmp_path, "blob.bin", b"\x00\x01\xff" * 100) == []


def test_repo_is_clean():
    import subprocess
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True).stdout.split()
    assert guard.main([str(ROOT / f) for f in files]) == 0
