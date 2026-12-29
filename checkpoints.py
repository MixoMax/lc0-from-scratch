"""The main thread freezes tensors and rows. A single background thread persists them."""

import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import httpx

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
    import torch

    return torch


def mount_google_drive(mount_point="/content/drive"):
    """Mount Google Drive in Colab if MyDrive is not already present."""
    mp = Path(mount_point)
    mydrive = mp / "MyDrive"
    if mydrive.is_dir():
        return mydrive
    try:
        from google.colab import drive  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            f"{mydrive} does not exist and google.colab is unavailable. "
            "Run inside Google Colab or mount Drive manually before using --gdrive-dir."
        ) from exc
    try:
        drive.mount(str(mp), force_remount=False)
    except Exception as exc:
        raise RuntimeError(f"Failed to mount Google Drive at {mp}: {exc}") from exc
    if not mydrive.is_dir():
        raise RuntimeError(f"Google Drive mounted at {mp}, but {mydrive} is missing.")
    return mydrive


def _copy_chunked_fsync(src_path, dst_path, chunk_size=COPY_CHUNK, fsync=True):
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
            written, digest = _copy_chunked_fsync(src, tmp)
            if written != src_size or written == 0:
                raise OSError(f"truncated copy from {src} ({written}/{src_size} bytes)")
            if expected_sha is not None and digest != expected_sha:
                raise ValueError(f"sha256 mismatch: got {digest}, expected {expected_sha}")
            if expected_prefix is not None and not digest.startswith(expected_prefix):
                raise ValueError(f"sha256 prefix mismatch: got {digest[:8]}, expected {expected_prefix}")
            data = torch.load(tmp, map_location="cpu", weights_only=True)
            if data.get("format") not in (1, 2):
                raise ValueError(f"unsupported checkpoint format: {data.get('format')}")
            del data
            os.replace(tmp, dest)
            return digest
        finally:
            tmp.unlink(missing_ok=True)

    def download_latest(self, dest, allow_empty=True):
        """Restore the newest valid checkpoint from Drive, falling back on corruption."""
        manifest = self._read_manifest()
        manifest_name = manifest.get("filename") if isinstance(manifest, dict) else None
        manifest_sha = manifest.get("sha256") if isinstance(manifest, dict) else None

        candidates = sorted(
            (p for p in self.checkpoints_dir.glob("*.pt") if p.is_file()),
            key=lambda p: p.name,
            reverse=True,
        )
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
            return None
        raise FileNotFoundError(f"no valid checkpoint found in {self.root}")

    def download_object(self, sha, dest, expected=None):
        src = self.replay_dir / sha
        if not src.is_file():
            raise FileNotFoundError(f"missing Drive replay shard {sha}")
        want = expected or sha
        tmp = Path(dest).with_suffix(".download")
        try:
            src_size = src.stat().st_size
            written, digest = _copy_chunked_fsync(src, tmp, fsync=False)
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
        copied = 0
        if not self.xla_cache_dir.is_dir():
            return 0
        for src in self.xla_cache_dir.rglob("*"):
            if not src.is_file() or src.name.endswith(".partial"):
                continue
            rel = src.relative_to(self.xla_cache_dir)
            dst = dst_root / rel
            try:
                src_size = src.stat().st_size
                if dst.is_file() and dst.stat().st_size == src_size:
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_name(dst.name + ".partial")
                try:
                    written, _ = _copy_chunked_fsync(src, tmp)
                    if written == src_size:
                        os.replace(tmp, dst)
                        copied += 1
                finally:
                    tmp.unlink(missing_ok=True)
            except OSError as exc:
                print(f"warning: failed to restore XLA cache file {rel}: {exc}", flush=True)
        return copied

    def sync_xla_cache_to_drive(self, local_dir):
        """Copy XLA compilation cache files from local_dir into Drive (skip matching sizes)."""
        src_root = Path(local_dir)
        if not src_root.is_dir():
            return 0
        self.xla_cache_dir.mkdir(parents=True, exist_ok=True)
        copied = 0
        for src in src_root.rglob("*"):
            if not src.is_file() or src.name.endswith(".partial"):
                continue
            rel = src.relative_to(src_root)
            dst = self.xla_cache_dir / rel
            try:
                src_size = src.stat().st_size
                if dst.is_file() and dst.stat().st_size == src_size:
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_name(dst.name + ".partial")
                try:
                    written, _ = _copy_chunked_fsync(src, tmp)
                    if written == src_size:
                        os.replace(tmp, dst)
                        copied += 1
                finally:
                    tmp.unlink(missing_ok=True)
            except OSError as exc:
                print(f"warning: failed to backup XLA cache file {rel}: {exc}", flush=True)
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

    def download(self, route, dest, expected=None, allow_empty=False):
        def fetch():
            with self.client.stream("GET", route) as r:
                if allow_empty and r.status_code == 404 and r.headers.get("x-chess-store") == "1":
                    return None
                r.raise_for_status()
                want = expected or r.headers["x-checkpoint-sha256"]
                h = hashlib.sha256()
                tmp = dest.with_suffix(".download")
                try:
                    with tmp.open("wb") as f:
                        for chunk in r.iter_bytes(1024**2):
                            f.write(chunk)
                            h.update(chunk)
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

    def load(self, pinned_local=False):
        torch = _import_torch()

        if self.remote and not (pinned_local and self.latest.exists()):
            if isinstance(self.remote, GoogleDriveRemote):
                self.parent = self.remote.download_latest(self.latest, allow_empty=True)
            else:
                self.parent = self.remote.download("latest", self.latest, allow_empty=True)
            if self.parent is None:
                if self.latest.exists():
                    raise RuntimeError(
                        "remote store is empty but workdir contains a checkpoint; use a fresh workdir"
                    )
                return None
        elif self.latest.exists():
            self.parent = file_hash(self.latest)
        else:
            return None
        data = torch.load(self.latest, map_location="cpu", weights_only=True)
        if data.get("format") not in (1, 2):
            raise ValueError(f"unsupported checkpoint format: {data.get('format')}")
        self.refs, self.saved = data["replay"], data["rows"]
        missing = []
        for lo, hi, sha in self.refs:
            if not re.fullmatch(r"[0-9a-f]{64}", sha) or not (0 <= lo < hi <= self.saved):
                raise ValueError("invalid replay reference")
            p = self.shards / sha
            if p.exists() and file_hash(p) == sha:
                continue
            if not self.remote:
                raise OSError(f"missing/corrupt local shard {sha}")
            missing.append((sha, p))
        if missing:
            is_drive = isinstance(self.remote, GoogleDriveRemote)

            def _fetch(item):
                sha, p = item
                if is_drive:
                    self.remote.download_object(sha, p, expected=sha)
                else:
                    self.remote.download("objects/" + sha, p, expected=sha)

            if len(missing) > 1:
                with ThreadPoolExecutor(max_workers=min(8, len(missing))) as pool:
                    list(pool.map(_fetch, missing))
            else:
                _fetch(missing[0])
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
