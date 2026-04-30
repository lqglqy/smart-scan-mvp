"""Smoke tests for 02_crawl_metadata.py.

Builds a tiny temp directory tree and asserts the crawler's output format,
default and custom exclusion handling, --max-files capping, and nonzero
exit on a missing root path.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "02_crawl_metadata.py"

LINE_RE = re.compile(
    r"^Path: (?P<path>.+) \| Size: (?P<size>\d+) \| Owner: (?P<owner>\S+) \| Perms: 0o[0-7]+$"
)


@pytest.fixture
def sample_tree(tmp_path: Path) -> Path:
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "file1.txt").write_text("hello")
    (tmp_path / "a" / "file2.log").write_text("world\nworld")
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "binary.bin").write_bytes(b"\x00" * 256)
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "should_be_skipped.js").write_text("nope")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "HEAD").write_text("ref: refs/heads/main")
    return tmp_path


def test_script_exists():
    assert SCRIPT.exists()


def test_basic_crawl_format(sample_tree: Path, tmp_path: Path):
    out = tmp_path / "corpus.txt"
    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(sample_tree), "--out", str(out), "--workers", "2"],
        capture_output=True, text=True, cwd=REPO_ROOT, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    lines = out.read_text().strip().splitlines()
    assert len(lines) >= 3  # at least file1.txt, file2.log, binary.bin
    for line in lines:
        assert LINE_RE.match(line), f"Bad format: {line!r}"


def test_default_excludes_node_modules_and_git(sample_tree: Path, tmp_path: Path):
    out = tmp_path / "corpus.txt"
    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(sample_tree), "--out", str(out), "--workers", "2"],
        capture_output=True, text=True, cwd=REPO_ROOT, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    text = out.read_text()
    assert "/node_modules/" not in text
    assert "/.git/" not in text


def test_custom_exclude(sample_tree: Path, tmp_path: Path):
    out = tmp_path / "corpus.txt"
    result = subprocess.run(
        [
            sys.executable, str(SCRIPT), str(sample_tree),
            "--out", str(out), "--workers", "2",
            "--exclude", "*.log",
        ],
        capture_output=True, text=True, cwd=REPO_ROOT, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    text = out.read_text()
    assert "file2.log" not in text
    assert "file1.txt" in text


def test_max_files_limit(sample_tree: Path, tmp_path: Path):
    out = tmp_path / "corpus.txt"
    result = subprocess.run(
        [
            sys.executable, str(SCRIPT), str(sample_tree),
            "--out", str(out), "--workers", "2", "--max-files", "2",
        ],
        capture_output=True, text=True, cwd=REPO_ROOT, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    lines = [l for l in out.read_text().splitlines() if l]
    assert len(lines) == 2


def test_nonexistent_root_exits_nonzero(tmp_path: Path):
    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(tmp_path / "does_not_exist"), "--out", str(tmp_path / "x")],
        capture_output=True, text=True, cwd=REPO_ROOT, timeout=30,
    )
    assert result.returncode != 0
