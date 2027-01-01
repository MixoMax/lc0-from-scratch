"""The main thread freezes tensors and rows. A single background thread persists them."""

import hashlib
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from status import ProgressBar, format_bytes, format_duration, log_status, status_phase

PART = 16 * 1024**2
COPY_CHUNK = 4 * 1024**2
_CKPT_SHA_RE = re.compile(r"_([0-9a-f]{8})\.pt$")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _import_torch():
    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    if "torch" not in sys.modules:
        with status_phase("checkpoint", "importing PyTorch for checkpoint I/O"):
            import torch
        return torch
    import torch

    return torch


def mount_google_drive(mount_point="/content/drive"):
    """Mount Google Drive in Colab if MyDrive is not already present."""
    mp = Path(mount_point)
    mydrive = mp / "MyDrive"
    if mydrive.is_dir():
        log_status("gdrive", f"Google Drive already mounted at {mydrive}")
        return mydrive
    try:
        from google.colab import drive  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            f"{mydrive} does not exist and google.colab is unavailable. "
            "Run inside Google Colab or mount Drive manually before using --gdrive-dir."
        ) from exc
    try:
        with status_phase("gdrive", f"mounting Google Drive at {mp}"):
            drive.mount(str(mp), force_remount=False)
    except Exception as exc:
        raise RuntimeError(f"Failed to mount Google Drive at {mp}: {exc}") from exc
    if not mydrive.is_dir():
        raise RuntimeError(f"Google Drive mounted at {mp}, but {mydrive} is missing.")
    return mydrive


def _copy_chunked_fsync(src_path, dst_path, chunk_size=COPY_CHUNK, fsync=True, on_bytes=None):
    """Copy src_path to dst_path in chunk_size blocks with optional flush + fsync; return (size, sha256)."""
    src = Path(src_path)
    dst = Path(dst_path)
    h = hashlib.sha256()
    written = 0
    with src.open("rb") as fsrc, dst.open("wb") as fdst:
        while block := fsrc.read(chunk_size):
            fdst.write(block)
            h.update(block)
            written += len(block)
            if on_bytes is not None:
                on_bytes(len(block))
        if fsync:
            fdst.flush()
            os.fsync(fdst.fileno())
    return written, h.hexdigest()


class GoogleDriveRemote:
    """FUSE-safe Google Drive checkpoint and replay shard store."""

    def __init__(
        self,
        gdrive_dir,
        keep=0,
        mirror_latest=True,
        mount_point="/content/drive",
        auto_mount=False,
    ):
        if auto_mount:
            mount_google_drive(mount_point)
        self.root = Path(gdrive_dir)
        self.checkpoints_dir = self.root / "checkpoints"
        self.replay_dir = self.root / "replay"
        self.xla_cache_dir = self.root / "xla_cache"
        self.latest_path = self.root / "latest.pt"
        self.manifest_path = self.root / "latest.json"
        self.keep = int(keep)
        self.mirror_latest = bool(mirror_latest)
        self.draining = threading.Event()

        with status_phase("gdrive", f"initializing Google Drive store at {self.root}"):
            self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
            self.replay_dir.mkdir(parents=True, exist_ok=True)
            self.xla_cache_dir.mkdir(parents=True, exist_ok=True)

    def _safe_copy_verified(self, src_path, dst_path, expected_sha=None):
        src = Path(src_path)
        dst = Path(dst_path)
        src_size = src.stat().st_size
        tmp = dst.with_name(dst.name + ".partial")
        try:
            written, digest = _copy_chunked_fsync(src, tmp)
            if written != src_size or tmp.stat().st_size != src_size:
                raise OSError(f"size mismatch copying {src} -> {dst}: {written} vs {src_size}")
            if expected_sha is not None and digest != expected_sha:
                raise OSError(f"stream sha256 mismatch copying {src} -> {dst}")
            readback_sha = file_hash(tmp)
            if expected_sha is not None and readback_sha != expected_sha:
                raise OSError(f"readback sha256 mismatch for {dst}: {readback_sha} vs {expected_sha}")
            if readback_sha != digest:
                raise OSError(f"readback sha256 mismatch for {dst}: {readback_sha} vs {digest}")
            os.replace(tmp, dst)
            return readback_sha
        finally:
            tmp.unlink(missing_ok=True)

    def _read_manifest(self):
        if not self.manifest_path.is_file():
            return None
        try:
            return json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"warning: failed to read Drive manifest {self.manifest_path}: {exc}", flush=True)
            return None

    def _write_manifest(self, manifest):
        data = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
        tmp = self.manifest_path.with_name(self.manifest_path.name + ".partial")
        try:
            with tmp.open("wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.manifest_path)
        finally:
            tmp.unlink(missing_ok=True)

    def commit(self, src_path, sha, step, rows, refs, parent=None):
        """Copy a local pending checkpoint safely to Drive and update manifest / mirror."""
        now_utc = datetime.now(timezone.utc)
        stamp = now_utc.strftime("%Y-%m-%d_%H-%M")
        name = f"{stamp}_step{int(step):08d}_{sha[:8]}.pt"
        dst = self.checkpoints_dir / name

        self._safe_copy_verified(src_path, dst, expected_sha=sha)

        manifest = {
            "filename": name,
            "sha256": sha,
            "parent": parent,
            "step": int(step),
            "rows": int(rows),
            "replay": [r[2] for r in refs],
            "utc": now_utc.isoformat(),
        }
        self._write_manifest(manifest)

        if self.mirror_latest:
            self._safe_copy_verified(src_path, self.latest_path, expected_sha=sha)

        if self.keep > 0:
            files = sorted(
                (p for p in self.checkpoints_dir.glob("*.pt") if p.is_file()),
                key=lambda p: p.name,
                reverse=True,
            )
            for old in files[self.keep :]:
                try:
                    old.unlink()
                except OSError as exc:
                    print(f"warning: failed to prune old Drive checkpoint {old.name}: {exc}", flush=True)

    def _try_restore_candidate(self, src, dest, expected_sha=None, expected_prefix=None):
        torch = _import_torch()

        tmp = Path(dest).with_suffix(".download")
        try:
            src_size = src.stat().st_size
            t0 = time.monotonic()
            log_status(
                "checkpoint",
                f"downloading checkpoint {src.name} ({format_bytes(src_size)}) from Drive...",
            )
            with ProgressBar(
                "checkpoint", f"downloading {src.name}", total_bytes=src_size
            ) as bar:
                written, digest = _copy_chunked_fsync(
                    src, tmp, chunk_size=1024**2, on_bytes=bar.add_bytes
                )
                _, avg_mbps = bar.finish()
            if written != src_size or written == 0:
                raise OSError(f"truncated copy from {src} ({written}/{src_size} bytes)")
            if expected_sha is not None and digest != expected_sha:
                raise ValueError(f"sha256 mismatch: got {digest}, expected {expected_sha}")
            if expected_prefix is not None and not digest.startswith(expected_prefix):
                raise ValueError(f"sha256 prefix mismatch: got {digest[:8]}, expected {expected_prefix}")
            with status_phase("checkpoint", f"validating checkpoint {src.name}"):
                data = torch.load(tmp, map_location="cpu", weights_only=True)
                if data.get("format") not in (1, 2):
                    raise ValueError(f"unsupported checkpoint format: {data.get('format')}")
                del data
            os.replace(tmp, dest)
            log_status(
                "checkpoint",
                f"finished restoring checkpoint {src.name} in {format_duration(time.monotonic() - t0)} "
                f"({format_bytes(src_size)}, avg {avg_mbps:.1f} Mbit/s)",
            )
            return digest
        finally:
            tmp.unlink(missing_ok=True)

    def download_latest(self, dest, allow_empty=True):
        """Restore the newest valid checkpoint from Drive, falling back on corruption."""
        with status_phase(
            "checkpoint", f"scanning Drive checkpoints in {self.checkpoints_dir}"
        ) as ph:
            manifest = self._read_manifest()
            manifest_name = manifest.get("filename") if isinstance(manifest, dict) else None
            manifest_sha = manifest.get("sha256") if isinstance(manifest, dict) else None

            candidates = sorted(
                (p for p in self.checkpoints_dir.glob("*.pt") if p.is_file()),
                key=lambda p: p.name,
                reverse=True,
            )
            ph.done_detail = f"{len(candidates)} candidates"
        for cand in candidates:
            m = _CKPT_SHA_RE.search(cand.name)
            expected_prefix = m.group(1) if m else None
            expected_sha = manifest_sha if (manifest_name == cand.name and manifest_sha) else None
            try:
                sha = self._try_restore_candidate(
                    cand, dest, expected_sha=expected_sha, expected_prefix=expected_prefix
                )
                if cand != candidates[0]:
                    print(f"warning: restored fallback Drive checkpoint {cand.name}", flush=True)
                return sha
            except Exception as exc:
                print(
                    f"warning: skipping corrupt/incomplete Drive checkpoint {cand.name}: {exc}",
                    flush=True,
                )

        if self.latest_path.is_file():
            try:
                sha = self._try_restore_candidate(self.latest_path, dest, expected_sha=None)
                if manifest_sha and sha != manifest_sha:
                    print(
                        f"warning: Drive latest.pt sha {sha[:12]} differs from manifest {manifest_sha[:12]}",
                        flush=True,
                    )
                return sha
            except Exception as exc:
                print(f"warning: Drive latest.pt is invalid ({exc})", flush=True)

        if allow_empty:
            log_status("checkpoint", "no existing checkpoint found in Drive; starting fresh")
            return None
        raise FileNotFoundError(f"no valid checkpoint found in {self.root}")

    def download_object(self, sha, dest, expected=None, on_bytes=None):
        src = self.replay_dir / sha
        if not src.is_file():
            raise FileNotFoundError(f"missing Drive replay shard {sha}")
        want = expected or sha
        tmp = Path(dest).with_suffix(".download")
        try:
            src_size = src.stat().st_size
            written, digest = _copy_chunked_fsync(
                src,
                tmp,
                chunk_size=1024**2 if on_bytes is not None else COPY_CHUNK,
                fsync=False,
                on_bytes=on_bytes,
            )
            if written != src_size:
                raise OSError(f"size mismatch downloading Drive shard {sha}")
            if digest != want:
                raise OSError(f"checksum mismatch downloading Drive shard {sha}")
            os.replace(tmp, dest)
            return want
        finally:
            tmp.unlink(missing_ok=True)

    def put_object(self, sha, data):
        dst = self.replay_dir / sha
        if dst.is_file():
            try:
                if dst.stat().st_size == len(data):
                    return
            except OSError:
                pass
        tmp = self.replay_dir / (sha + ".partial")
        try:
            with tmp.open("wb") as f:
                view = memoryview(data)
                for off in range(0, len(view), COPY_CHUNK):
                    f.write(view[off : off + COPY_CHUNK])
                f.flush()
                os.fsync(f.fileno())
            if tmp.stat().st_size != len(data):
                raise OSError(f"size mismatch writing Drive shard {sha}")
            got = file_hash(tmp)
            if got != sha:
                raise OSError(f"readback sha256 mismatch writing Drive shard {sha}: {got}")
            os.replace(tmp, dst)
        finally:
            tmp.unlink(missing_ok=True)

    def sync_xla_cache_from_drive(self, local_dir):
        """Copy XLA compilation cache files from Drive into local_dir (skip matching sizes)."""
        dst_root = Path(local_dir)
        dst_root.mkdir(parents=True, exist_ok=True)
        if not self.xla_cache_dir.is_dir():
            return 0
        to_copy = []
        skipped = 0
        with status_phase(
            "xla_cache", f"scanning XLA cache in Drive ({self.xla_cache_dir})"
        ) as ph:
            for src in self.xla_cache_dir.rglob("*"):
                if not src.is_file() or src.name.endswith(".partial"):
                    continue
                rel = src.relative_to(self.xla_cache_dir)
                dst = dst_root / rel
                try:
                    src_size = src.stat().st_size
                    if dst.is_file() and dst.stat().st_size == src_size:
                        skipped += 1
                        continue
                    to_copy.append((src, dst, rel, src_size))
                except OSError as exc:
                    print(f"warning: failed to inspect XLA cache file {rel}: {exc}", flush=True)
            ph.done_detail = f"{len(to_copy)} to restore, {skipped} up to date"
        if not to_copy:
            return 0
        total_bytes = sum(sz for _, _, _, sz in to_copy)
        copied = 0
        log_status(
            "xla_cache",
            f"restoring {len(to_copy)} XLA cache files ({format_bytes(total_bytes)}) from Drive...",
        )
        with ProgressBar(
            "xla_cache",
            "restoring XLA cache",
            total_items=len(to_copy),
            total_bytes=total_bytes,
            unit="files",
        ) as bar:
            for src, dst, rel, src_size in to_copy:
                try:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    tmp = dst.with_name(dst.name + ".partial")
                    try:
                        written, _ = _copy_chunked_fsync(
                            src, tmp, chunk_size=1024**2, on_bytes=bar.add_bytes
                        )
                        if written == src_size:
                            os.replace(tmp, dst)
                            copied += 1
                    finally:
                        tmp.unlink(missing_ok=True)
                except OSError as exc:
                    bar.log(f"warning: failed to restore XLA cache file {rel}: {exc}")
                bar.add_items(1)
            elapsed, avg_mbps = bar.finish()
        log_status(
            "xla_cache",
            f"finished restoring {copied} XLA cache files in {format_duration(elapsed)} "
            f"({format_bytes(bar.bytes_done)}, avg {avg_mbps:.1f} Mbit/s)",
        )
        return copied

    def sync_xla_cache_to_drive(self, local_dir):
        """Copy XLA compilation cache files from local_dir into Drive (skip matching sizes)."""
        src_root = Path(local_dir)
        if not src_root.is_dir():
            return 0
        self.xla_cache_dir.mkdir(parents=True, exist_ok=True)
        to_copy = []
        skipped = 0
        with status_phase(
            "xla_cache", f"scanning local XLA cache ({src_root})"
        ) as ph:
            for src in src_root.rglob("*"):
                if not src.is_file() or src.name.endswith(".partial"):
                    continue
                rel = src.relative_to(src_root)
                dst = self.xla_cache_dir / rel
                try:
                    src_size = src.stat().st_size
                    if dst.is_file() and dst.stat().st_size == src_size:
                        skipped += 1
                        continue
                    to_copy.append((src, dst, rel, src_size))
                except OSError as exc:
                    print(f"warning: failed to inspect XLA cache file {rel}: {exc}", flush=True)
            ph.done_detail = f"{len(to_copy)} to backup, {skipped} up to date"
        if not to_copy:
            return 0
        total_bytes = sum(sz for _, _, _, sz in to_copy)
        copied = 0
        log_status(
            "xla_cache",
            f"backing up {len(to_copy)} XLA cache files ({format_bytes(total_bytes)}) to Drive...",
        )
        with ProgressBar(
            "xla_cache",
            "backing up XLA cache",
            total_items=len(to_copy),
            total_bytes=total_bytes,
            unit="files",
        ) as bar:
            for src, dst, rel, src_size in to_copy:
                try:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    tmp = dst.with_name(dst.name + ".partial")
                    try:
                        written, _ = _copy_chunked_fsync(
                            src, tmp, chunk_size=1024**2, on_bytes=bar.add_bytes
                        )
                        if written == src_size:
                            os.replace(tmp, dst)
                            copied += 1
                    finally:
                        tmp.unlink(missing_ok=True)
                except OSError as exc:
                    bar.log(f"warning: failed to backup XLA cache file {rel}: {exc}")
                bar.add_items(1)
            elapsed, avg_mbps = bar.finish()
        log_status(
            "xla_cache",
            f"finished backing up {copied} XLA cache files in {format_duration(elapsed)} "
            f"({format_bytes(bar.bytes_done)}, avg {avg_mbps:.1f} Mbit/s)",
        )
        return copied

    def close(self):
        pass


class Remote:
    def __init__(self, url, token):
        parts = urlsplit(url)
        if parts.scheme != "https" and not (
            parts.scheme == "http" and parts.hostname in ("localhost", "127.0.0.1", "::1")
        ):
            raise ValueError("checkpoint URL must use HTTPS (HTTP is supported on loopback)")
        if not token:
            raise ValueError("set CHECKPOINT_TOKEN")
        self.draining = threading.Event()
        self.client = httpx.Client(
            base_url=url.rstrip("/") + "/",
            headers={"Authorization": "Bearer " + token},
            timeout=httpx.Timeout(90, connect=10),
            trust_env=parts.hostname not in ("localhost", "127.0.0.1", "::1"),
        )

    def retry(self, func, upload=False):
        attempt = 0
        while True:
            try:
                return func()
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                if (
                    isinstance(exc, httpx.HTTPStatusError)
                    and exc.response.status_code not in (408, 429)
                    and exc.response.status_code < 500
                ):
                    raise
                attempt += 1
                if attempt >= 5 and (not upload or self.draining.is_set()):
                    raise
                delay = min(30, 2 ** min(attempt - 1, 5))
                if upload:
                    print(
                        f"checkpoint transfer delayed ({type(exc).__name__}); retry in {delay}s",
                        flush=True,
                    )
                if attempt < 5:
                    time.sleep(delay)
                else:
                    self.draining.wait(delay)

    def download(
        self, route, dest, expected=None, allow_empty=False, on_bytes=None, progress_label=None
    ):
        def fetch():
            with self.client.stream("GET", route) as r:
                if allow_empty and r.status_code == 404 and r.headers.get("x-chess-store") == "1":
                    return None
                r.raise_for_status()
                want = expected or r.headers["x-checkpoint-sha256"]
                content_length = None
                if progress_label is not None:
                    raw_len = r.headers.get("content-length")
                    if raw_len:
                        try:
                            content_length = int(raw_len)
                        except ValueError:
                            content_length = None
                h = hashlib.sha256()
                tmp = dest.with_suffix(".download")
                try:
                    if progress_label is not None:
                        with ProgressBar(
                            "checkpoint", progress_label, total_bytes=content_length
                        ) as bar:
                            with tmp.open("wb") as f:
                                for chunk in r.iter_bytes(1024**2):
                                    f.write(chunk)
                                    h.update(chunk)
                                    bar.add_bytes(len(chunk))
                                    if on_bytes is not None:
                                        on_bytes(len(chunk))
                            elapsed, avg_mbps = bar.finish()
                        log_status(
                            "checkpoint",
                            f"finished {progress_label} in {format_duration(elapsed)} "
                            f"({format_bytes(bar.bytes_done)}, avg {avg_mbps:.1f} Mbit/s)",
                        )
                    else:
                        with tmp.open("wb") as f:
                            for chunk in r.iter_bytes(1024**2):
                                f.write(chunk)
                                h.update(chunk)
                                if on_bytes is not None:
                                    on_bytes(len(chunk))
                    if want != h.hexdigest():
                        raise OSError(f"checksum mismatch downloading {route}")
                    os.replace(tmp, dest)
                finally:
                    tmp.unlink(missing_ok=True)
                return want

        return self.retry(fetch)

    def put(self, sha, data):
        self.retry(
            lambda: self.client.post("objects/" + sha, content=data).raise_for_status(), upload=True
        )

    def commit(self, parent, sha, parts, replay):
        body = {"parent": parent, "sha": sha, "parts": parts, "replay": [r[2] for r in replay]}
        self.retry(lambda: self.client.post("commit", json=body).raise_for_status(), upload=True)

    def close(self):
        self.client.close()


def freeze_tensors(obj):
    torch = _import_torch()

    if isinstance(obj, torch.Tensor):
        return obj.detach().to("cpu", copy=True)
    if isinstance(obj, dict):
        return {k: freeze_tensors(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(freeze_tensors(v) for v in obj)
    return obj


class Store:
    def __init__(self, directory, remote=None):
        self.dir = Path(directory)
        self.shards = self.dir / "replay"
        self.shards.mkdir(parents=True, exist_ok=True)
        self.latest = self.dir / "latest.pt"
        self.remote = remote
        self.parent = None
        self.refs = []
        self.saved = 0
        self.job = None
        self.pool = ThreadPoolExecutor(max_workers=1)

    def load(self, pinned_local=False, validate=None):
        torch = _import_torch()

        if self.remote and not (pinned_local and self.latest.exists()):
            if isinstance(self.remote, GoogleDriveRemote):
                self.parent = self.remote.download_latest(self.latest, allow_empty=True)
            else:
                log_status("checkpoint", "downloading latest checkpoint from server...")
                self.parent = self.remote.download(
                    "latest",
                    self.latest,
                    allow_empty=True,
                    progress_label="downloading latest.pt",
                )
                if self.parent is None:
                    log_status("checkpoint", "remote store is empty; starting fresh")
            if self.parent is None:
                if self.latest.exists():
                    raise RuntimeError(
                        "remote store is empty but workdir contains a checkpoint; use a fresh workdir"
                    )
                return None
        elif self.latest.exists():
            with status_phase("checkpoint", f"verifying local checkpoint {self.latest}"):
                self.parent = file_hash(self.latest)
        else:
            log_status("checkpoint", "no existing checkpoint found; starting fresh")
            return None
        ckpt_size = self.latest.stat().st_size
        with status_phase(
            "checkpoint", f"loading checkpoint into memory ({format_bytes(ckpt_size)})"
        ) as ph:
            data = torch.load(self.latest, map_location="cpu", weights_only=True)
            if data.get("format") not in (1, 2):
                raise ValueError(f"unsupported checkpoint format: {data.get('format')}")
            self.refs, self.saved = data["replay"], data["rows"]
            ph.done_detail = (
                f"format={data.get('format')}, step={data.get('step')}, "
                f"rows={self.saved:,}, replay_shards={len(self.refs)}"
            )
        if validate is not None:
            validate(data)
        existing = []
        missing = []
        for lo, hi, sha in self.refs:
            if not re.fullmatch(r"[0-9a-f]{64}", sha) or not (0 <= lo < hi <= self.saved):
                raise ValueError("invalid replay reference")
            p = self.shards / sha
            if p.exists():
                existing.append((sha, p))
            else:
                if not self.remote:
                    raise OSError(f"missing/corrupt local shard {sha}")
                missing.append((sha, p))
        if existing:
            total_existing_bytes = sum(p.stat().st_size for _, p in existing)
            corrupt = 0
            log_status(
                "replay",
                f"verifying {len(existing)} cached local replay shards "
                f"({format_bytes(total_existing_bytes)})...",
            )
            with ProgressBar(
                "replay",
                "verifying local shards",
                total_items=len(existing),
                total_bytes=total_existing_bytes,
                unit="shards",
            ) as bar:
                for sha, p in existing:
                    sz = p.stat().st_size
                    if file_hash(p) != sha:
                        corrupt += 1
                        if not self.remote:
                            raise OSError(f"missing/corrupt local shard {sha}")
                        missing.append((sha, p))
                    bar.update(items=1, nbytes=sz)
                elapsed, _ = bar.finish()
            log_status(
                "replay",
                f"finished verifying {len(existing)} cached local replay shards in "
                f"{format_duration(elapsed)} ({len(existing) - corrupt} valid, {corrupt} corrupt)",
            )
        if missing:
            is_drive = isinstance(self.remote, GoogleDriveRemote)
            src_label = "Google Drive" if is_drive else "server"
            workers = min(8, len(missing))
            log_status(
                "replay",
                f"downloading {len(missing)} replay shards from {src_label} "
                f"({len(self.refs) - len(missing)} already cached, workers={workers})...",
            )
            with ProgressBar(
                "replay",
                "downloading shards",
                total_items=len(missing),
                unit="shards",
            ) as bar:
                def _fetch(item):
                    sha, p = item
                    if is_drive:
                        self.remote.download_object(sha, p, expected=sha, on_bytes=bar.add_bytes)
                    else:
                        self.remote.download(
                            "objects/" + sha, p, expected=sha, on_bytes=bar.add_bytes
                        )
                    bar.add_items(1)

                if len(missing) > 1:
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        list(pool.map(_fetch, missing))
                else:
                    _fetch(missing[0])
                elapsed, avg_mbps = bar.finish()
            log_status(
                "replay",
                f"finished downloading {len(missing)} replay shards in {format_duration(elapsed)} "
                f"({format_bytes(bar.bytes_done)}, avg {avg_mbps:.1f} Mbit/s)",
            )
        elif self.refs:
            log_status("replay", f"all {len(self.refs)} replay shards already cached locally")
        return data

    def poll(self, wait=False):
        if wait and self.remote:
            self.remote.draining.set()
        if self.job is None:
            return True
        if not wait and not self.job.done():
            return False
        self.parent, self.refs, self.saved = self.job.result()
        self.job = None
        return True

    def submit(self, state, replay, already_frozen=False):
        if not self.poll():
            return False
        chunks = replay.freeze(self.saved)
        refs = [r for r in self.refs if r[1] > replay.total - len(replay)]
        payload = state if already_frozen else freeze_tensors(state)
        self.job = self.pool.submit(self._write, payload, refs, chunks, self.parent)
        return True

    def _write(self, state, refs, chunks, parent):
        torch = _import_torch()

        from replay import encode_shard

        started = time.monotonic()
        uploaded = 0
        is_drive = isinstance(self.remote, GoogleDriveRemote)
        for lo, hi, arrays in chunks:
            data = encode_shard(arrays)
            sha = sha256(data)
            path = self.shards / sha
            if not path.exists():
                tmp = path.with_suffix(".tmp")
                tmp.write_bytes(data)
                os.replace(tmp, path)
            if is_drive:
                self.remote.put_object(sha, data)
            elif self.remote:
                self.remote.put(sha, data)
            refs.append((lo, hi, sha))
            uploaded += len(data)
        state["replay"] = refs
        tmp = self.dir / "pending.pt"
        torch.save(state, tmp)
        sha = file_hash(tmp)
        if is_drive:
            uploaded += tmp.stat().st_size
            self.remote.commit(tmp, sha, state["step"], state["rows"], refs, parent=parent)
        elif self.remote:
            parts = []
            with tmp.open("rb") as f:
                while block := f.read(PART):
                    part = sha256(block)
                    self.remote.put(part, block)
                    parts.append(part)
                    uploaded += len(block)
            self.remote.commit(parent, sha, parts, refs)
        os.replace(tmp, self.latest)
        keep = {r[2] for r in refs}
        for p in self.shards.iterdir():
            if len(p.name) == 64 and p.name not in keep:
                p.unlink()
        print(
            f"checkpoint step={state['step']} rows={state['rows']} sha={sha[:12]} "
            f"payload_MiB={uploaded / 2**20:.1f} elapsed_s={time.monotonic() - started:.1f}",
            flush=True,
        )
        return sha, refs, state["rows"]

    def close(self):
        if self.remote:
            self.remote.draining.set()
        self.pool.shutdown(wait=True)
        if self.remote:
            self.remote.close()
