"""Crawl a filesystem and emit one metadata line per file.

Output line format:
    Path: <abs-path> | Size: <bytes> | Owner: <user> | Perms: 0o<mode>

Architecture: a single producer thread walks directories with os.scandir
(I/O-bound, releases the GIL during stat). A pool of worker threads pulls
file paths off a bounded queue, calls os.stat + pwd.getpwuid, formats lines,
and pushes them to a results queue. A single writer thread drains the
results queue to disk to keep writes serialized and line-buffered. The
writer also enforces --max-files so the cap is race-free regardless of
worker count.
"""
from __future__ import annotations

import argparse
import fnmatch
import os
import pwd
import queue
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DEFAULT_EXCLUDES = [
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    "*/Library/Caches",
    ".cache",
]

SENTINEL = None  # signals "no more work" on queues


def _matches_any(name_or_path: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatch(name_or_path, p) for p in patterns)


def _format_line(path: str, st: os.stat_result) -> str:
    try:
        owner = pwd.getpwuid(st.st_uid).pw_name
    except KeyError:
        owner = str(st.st_uid)
    perms = oct(st.st_mode & 0o7777)  # e.g. "0o644"
    return f"Path: {path} | Size: {st.st_size} | Owner: {owner} | Perms: {perms}"


def _walk(
    root: Path,
    excludes: list[str],
    work_q: "queue.Queue[str | None]",
    stop_event: threading.Event,
) -> int:
    """Producer: walk the tree and push file paths onto work_q. Returns count enqueued."""
    enqueued = 0
    stack: list[Path] = [root]
    while stack and not stop_event.is_set():
        d = stack.pop()
        try:
            with os.scandir(d) as it:
                for entry in it:
                    if stop_event.is_set():
                        break
                    name = entry.name
                    full_path = entry.path
                    if _matches_any(name, excludes) or _matches_any(full_path, excludes):
                        continue
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(Path(full_path))
                        elif entry.is_file(follow_symlinks=False):
                            work_q.put(full_path)
                            enqueued += 1
                    except OSError as e:
                        print(f"[skip] {full_path}: {e}", file=sys.stderr)
        except (PermissionError, FileNotFoundError, OSError) as e:
            print(f"[skip-dir] {d}: {e}", file=sys.stderr)
    return enqueued


def _process(
    path: str,
    results_q: "queue.Queue[str | None]",
    error_count: list[int],
    error_lock: threading.Lock,
) -> None:
    try:
        st = os.stat(path, follow_symlinks=False)
        results_q.put(_format_line(path, st))
    except (PermissionError, FileNotFoundError, OSError) as e:
        with error_lock:
            error_count[0] += 1
        print(f"[skip] {path}: {e}", file=sys.stderr)


def _writer(
    out_path: Path,
    results_q: "queue.Queue[str | None]",
    written: list[int],
    max_files: int | None,
    stop_event: threading.Event,
) -> None:
    """Drain results_q to file. Enforces max_files by counting actual writes
    and signaling stop_event once the cap is hit. After stop, continues
    draining the queue (discarding) until SENTINEL arrives, so workers
    aren't blocked on a full queue. If the writer crashes, finally-clause
    sets stop_event and drains so workers can exit cleanly."""
    capped = False
    try:
        with out_path.open("w", buffering=1) as fh:  # line-buffered
            while True:
                item = results_q.get()
                if item is SENTINEL:
                    return
                if capped:
                    continue  # discard
                fh.write(item + "\n")
                written[0] += 1
                if written[0] % 5000 == 0:
                    print(f"[progress] wrote {written[0]} lines", file=sys.stderr)
                if max_files is not None and written[0] >= max_files:
                    capped = True
                    stop_event.set()
    finally:
        stop_event.set()
        # Drain anything still in flight so workers blocked on put() can exit.
        try:
            while True:
                item = results_q.get_nowait()
                if item is SENTINEL:
                    break
        except queue.Empty:
            pass


def crawl(
    root: Path,
    out: Path,
    workers: int,
    excludes: list[str],
    max_files: int | None,
) -> tuple[int, int]:
    work_q: "queue.Queue[str | None]" = queue.Queue(maxsize=10_000)
    results_q: "queue.Queue[str | None]" = queue.Queue(maxsize=10_000)
    stop_event = threading.Event()
    error_count = [0]
    error_lock = threading.Lock()
    written = [0]

    writer_thread = threading.Thread(
        target=_writer,
        args=(out, results_q, written, max_files, stop_event),
        daemon=True,
    )
    writer_thread.start()

    def consumer():
        while True:
            try:
                path = work_q.get(timeout=0.5)
            except queue.Empty:
                if stop_event.is_set():
                    return
                continue
            if path is SENTINEL:
                return
            _process(path, results_q, error_count, error_lock)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(consumer) for _ in range(workers)]
        _walk(root, excludes, work_q, stop_event)
        # Signal consumers to stop, then wait for them.
        for _ in range(workers):
            work_q.put(SENTINEL)
        for f in futs:
            f.result()

    # All workers done -> close writer.
    results_q.put(SENTINEL)
    writer_thread.join()
    return written[0], error_count[0]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="Filesystem root to crawl")
    p.add_argument("--out", type=Path, default=Path("corpus.txt"))
    p.add_argument("--workers", type=int, default=min(32, (os.cpu_count() or 4) * 4))
    p.add_argument(
        "--exclude",
        action="append",
        default=None,
        help="Exclude patterns (fnmatch). Repeatable. Adds to defaults.",
    )
    p.add_argument("--max-files", type=int, default=None, help="Stop after N files (for testing)")
    args = p.parse_args()

    if not args.root.exists():
        print(f"error: root path does not exist: {args.root}", file=sys.stderr)
        sys.exit(2)

    excludes = list(DEFAULT_EXCLUDES)
    if args.exclude:
        excludes.extend(args.exclude)

    written, errors = crawl(
        root=args.root.resolve(),
        out=args.out,
        workers=args.workers,
        excludes=excludes,
        max_files=args.max_files,
    )
    print(f"Done. Wrote {written} lines, skipped {errors} files due to errors.")


if __name__ == "__main__":
    main()
