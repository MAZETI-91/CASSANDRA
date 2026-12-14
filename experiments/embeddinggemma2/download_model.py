"""Resumable downloader & SHA256 verifier for google/embeddinggemma-2 (M6.1.1).

Downloads ONLY required files from official HuggingFace revision
`f9972ac22e696a105c482202646979e33e4b5a1e` into an isolated directory outside Git
(`D:\\Experiment Area\\cache\\huggingface\\cassandra_m611_embeddinggemma2`),
using native Windows curl.exe (-C - resumable) and verifying exact LFS SHA256 hashes.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading
import time
from pathlib import Path

os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

from huggingface_hub import HfApi

REPO_ID = "google/embeddinggemma-2"
PINNED_REVISION = "f9972ac22e696a105c482202646979e33e4b5a1e"
LOCAL_MODEL_DIR = Path(r"D:\Experiment Area\cache\huggingface\cassandra_m611_embeddinggemma2")
MANIFEST_OUT = Path(__file__).resolve().parent / "model_manifest.json"

SKIP_FILES = {".gitattributes"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_curl(url: str, dest: Path, expected_size: int) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (expected_size <= 0 or dest.stat().st_size == expected_size):
        print(f"  Already exists: {dest.name} ({dest.stat().st_size / (1024*1024):.2f} MB)", flush=True)
        return

    part = dest.with_suffix(dest.suffix + ".part")
    stop_evt = threading.Event()
    t0 = time.monotonic()
    start_size = part.stat().st_size if part.exists() else 0

    def _watcher() -> None:
        while not stop_evt.wait(10.0):
            cur = part.stat().st_size if part.exists() else 0
            elapsed = max(time.monotonic() - t0, 0.001)
            speed = max(0, cur - start_size) / (1024 * 1024) / elapsed
            pct = (cur / expected_size * 100.0) if expected_size else 0.0
            print(
                f"  [{dest.name}] {cur / (1024*1024):.1f}/{expected_size / (1024*1024):.1f} MB "
                f"({pct:.1f}%) @ {speed:.2f} MB/s",
                flush=True,
            )

    watcher = threading.Thread(target=_watcher, daemon=True)
    if expected_size > 10 * 1024 * 1024:
        watcher.start()
    try:
        for attempt in range(1, 6):
            cmd = [
                "curl.exe",
                "-fSL",
                "-C",
                "-",
                "--retry",
                "3",
                "--retry-delay",
                "2",
                "--connect-timeout",
                "30",
                "--speed-limit",
                "5000",
                "--speed-time",
                "45",
                "-o",
                str(part),
                url,
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if res.returncode == 0 and part.exists() and (expected_size <= 0 or part.stat().st_size == expected_size):
                part.replace(dest)
                return
            print(
                f"  curl attempt {attempt}/5 failed for {dest.name}: rc={res.returncode} "
                f"size={part.stat().st_size if part.exists() else 0}/{expected_size} "
                f"err={(res.stderr or '').strip()[-160:]}",
                flush=True,
            )
            if attempt == 5:
                raise RuntimeError(f"Failed downloading {dest.name}: rc={res.returncode}")
            time.sleep(2 * attempt)
    finally:
        stop_evt.set()
        if watcher.is_alive():
            watcher.join(timeout=1.0)


def main() -> None:
    LOCAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    info = api.repo_info(repo_id=REPO_ID, revision=PINNED_REVISION, files_metadata=True)
    files_manifest: list[dict] = []
    total_bytes = 0

    for sib in info.siblings or []:
        rel = sib.rfilename
        if rel in SKIP_FILES:
            continue
        expected_size = int(sib.size or 0)
        expected_lfs_sha = getattr(getattr(sib, "lfs", None), "sha256", None)
        url = f"https://huggingface.co/{REPO_ID}/resolve/{PINNED_REVISION}/{rel}"
        dest = LOCAL_MODEL_DIR / rel
        if expected_size > 10 * 1024 * 1024:
            print(f"Downloading {rel} ({expected_size / (1024*1024):.2f} MB)...", flush=True)
        _download_curl(url, dest, expected_size)
        actual_size = dest.stat().st_size
        actual_sha = _sha256(dest)
        if expected_lfs_sha and actual_sha.lower() != expected_lfs_sha.lower():
            raise RuntimeError(f"SHA256 mismatch on {rel}: {actual_sha} != {expected_lfs_sha}")
        total_bytes += actual_size
        files_manifest.append(
            {
                "rfilename": rel,
                "size_bytes": actual_size,
                "size_mb": round(actual_size / (1024 * 1024), 4),
                "sha256": actual_sha,
                "hf_lfs_sha256": expected_lfs_sha,
                "lfs_sha256_verified": bool(expected_lfs_sha and actual_sha.lower() == expected_lfs_sha.lower()),
            }
        )
        if expected_size > 10 * 1024 * 1024:
            print(f"  OK {rel}: {actual_size / (1024*1024):.2f} MB sha256={actual_sha[:16]}... verified={bool(expected_lfs_sha)}", flush=True)

    manifest = {
        "repo_id": REPO_ID,
        "revision": PINNED_REVISION,
        "license": "apache-2.0",
        "local_dir": str(LOCAL_MODEL_DIR),
        "total_size_bytes": total_bytes,
        "total_size_mb": round(total_bytes / (1024 * 1024), 2),
        "files": files_manifest,
    }
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"MODEL_MANIFEST_SAVED: {MANIFEST_OUT} (total={manifest['total_size_mb']} MB)", flush=True)


if __name__ == "__main__":
    main()
