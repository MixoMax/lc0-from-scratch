"""Uniform ring buffer, with immutable incremental shards for persistence."""

import io
import zipfile

import numpy as np

from encoding import MAX_LEGAL, N_ACTIONS, STATE_BYTES
from status import ProgressBar, format_bytes, format_duration, log_status

SHARD_ROWS = 4096
LEGACY_KEYS = ("states", "actions", "visits", "wdl")
V2_KEYS = ("states", "actions", "visits", "wdl", "q_root", "moves_left", "flags")


def unpack_finished(item):
    """Normalize a legacy 5-tuple or v2 8-tuple finished game into an 8-tuple."""
    n = len(item)
    if n == 8:
        states, ids, visits, wdl, capped, q_root, moves_left, flags = item
        return (
            states,
            ids,
            visits,
            wdl,
            bool(capped),
            np.asarray(q_root, dtype=np.float32),
            np.asarray(moves_left, dtype=np.uint16),
            np.asarray(flags, dtype=np.uint8),
        )
    if n == 5:
        states, ids, visits, wdl, capped = item
        rows = len(states)
        q_root = (wdl[:, 0] - wdl[:, 2]).astype(np.float32)
        moves_left = np.zeros(rows, dtype=np.uint16)
        flags = np.ones(rows, dtype=np.uint8)
        return states, ids, visits, wdl, bool(capped), q_root, moves_left, flags
    raise ValueError(f"expected 5-tuple or 8-tuple finished game, got length {n}")


class Replay:
    def __init__(self, capacity):
        self.capacity = capacity
        self.total = 0
        self.size = 0
        self.states = np.empty((capacity, STATE_BYTES), np.uint8)
        self.actions = np.empty((capacity, MAX_LEGAL), np.uint16)
        self.visits = np.empty_like(self.actions)
        self.wdl = np.empty((capacity, 3), np.float32)
        self.width = np.empty(capacity, np.uint16)
        self.q_root = np.empty(capacity, np.float32)
        self.moves_left = np.empty(capacity, np.uint16)
        self.flags = np.empty(capacity, np.uint8)

    def __len__(self):
        return self.size

    def append(self, states, actions, visits, wdl, q_root=None, moves_left=None, flags=None):
        n = len(states)
        if n == 0:
            return
        cap = self.capacity
        end = self.total + n
        take = min(n, cap)
        start = (end - take) % cap
        width = actions.shape[1]
        st_tail = states[-take:]
        ac_tail = actions[-take:]
        vi_tail = visits[-take:]
        wdl_tail = wdl[-take:]
        qr_tail = (
            (wdl_tail[:, 0] - wdl_tail[:, 2]).astype(np.float32)
            if q_root is None
            else q_root[-take:]
        )
        ml_tail = None if moves_left is None else moves_left[-take:]
        fl_tail = None if flags is None else flags[-take:]

        if start + take <= cap:
            spans = ((slice(start, start + take), slice(0, take)),)
        else:
            first = cap - start
            spans = ((slice(start, cap), slice(0, first)), (slice(0, take - first), slice(first, take)))

        for dst, src in spans:
            self.states[dst] = st_tail[src]
            self.actions[dst, :width] = ac_tail[src]
            if width < MAX_LEGAL:
                self.actions[dst, width:] = N_ACTIONS
            self.visits[dst, :width] = vi_tail[src]
            if width < MAX_LEGAL:
                self.visits[dst, width:] = 0
            self.wdl[dst] = wdl_tail[src]
            self.width[dst] = width
            self.q_root[dst] = qr_tail[src]
            self.moves_left[dst] = 0 if ml_tail is None else ml_tail[src]
            self.flags[dst] = 1 if fl_tail is None else fl_tail[src]

        self.total = end
        self.size = min(cap, self.size + n)

    def read(self, idx):
        width = int(self.width[idx].max())
        return self.states[idx], self.actions[idx, :width], self.visits[idx, :width], self.wdl[idx]

    def read_v2(self, idx):
        width = int(self.width[idx].max())
        return (
            self.states[idx],
            self.actions[idx, :width],
            self.visits[idx, :width],
            self.wdl[idx],
            self.q_root[idx],
            self.moves_left[idx],
            self.flags[idx],
        )

    def _sample_idx(self, rng, count):
        if self.size == self.capacity:
            return rng.integers(self.capacity, size=count)
        return (self.total - self.size + rng.integers(self.size, size=count)) % self.capacity

    def sample(self, rng, count, full_width=False):
        idx = self._sample_idx(rng, count)
        if full_width:
            return self.states[idx], self.actions[idx], self.visits[idx], self.wdl[idx]
        return self.read(idx)

    def sample_v2(self, rng, count, full_width=True):
        idx = self._sample_idx(rng, count)
        if full_width:
            return (
                self.states[idx],
                self.actions[idx],
                self.visits[idx],
                self.wdl[idx],
                self.q_root[idx],
                self.moves_left[idx],
                self.flags[idx],
            )
        return self.read_v2(idx)

    def freeze(self, since):
        start = max(since, self.total - len(self))
        chunks = []
        for lo in range(start, self.total, SHARD_ROWS):
            hi = min(lo + SHARD_ROWS, self.total)
            chunks.append((lo, hi, self.read_v2(np.arange(lo, hi) % self.capacity)))
        return chunks

    def restore(self, refs, directory, total):
        start = max(0, total - self.capacity)
        if refs:
            start = max(start, refs[0][0])
        self.total = start
        self.size = 0
        active_refs = [(lo, hi, sha) for lo, hi, sha in refs if hi > start]
        if active_refs:
            total_bytes = sum(
                (directory / sha).stat().st_size
                for _, _, sha in active_refs
                if (directory / sha).is_file()
            )
            expected_rows = max(0, total - start)
            log_status(
                "replay",
                f"loading {len(active_refs)} replay shards "
                f"({expected_rows:,} rows, {format_bytes(total_bytes)} compressed) into RAM...",
            )
            with ProgressBar(
                "replay",
                "loading into RAM",
                total_items=len(active_refs),
                total_bytes=total_bytes or None,
                unit="shards",
            ) as bar:
                for lo, hi, sha in active_refs:
                    if max(lo, start) != self.total:
                        raise ValueError("noncontiguous replay checkpoint")
                    shard_path = directory / sha
                    shard_sz = shard_path.stat().st_size if shard_path.is_file() else 0
                    with np.load(shard_path, allow_pickle=False) as data:
                        if len(data["states"]) != hi - lo:
                            raise ValueError("replay length mismatch")
                        skip = max(start - lo, 0)
                        files = set(data.files)
                        self.append(
                            data["states"][skip:],
                            data["actions"][skip:],
                            data["visits"][skip:],
                            data["wdl"][skip:],
                            q_root=data["q_root"][skip:] if "q_root" in files else None,
                            moves_left=data["moves_left"][skip:] if "moves_left" in files else None,
                            flags=data["flags"][skip:] if "flags" in files else None,
                        )
                    bar.update(items=1, nbytes=shard_sz, extra=f"{self.size:,} rows")
                elapsed, avg_mbps = bar.finish()
            log_status(
                "replay",
                f"finished loading {len(active_refs)} replay shards into RAM in "
                f"{format_duration(elapsed)} ({self.size:,} rows, {format_bytes(bar.bytes_done)}, "
                f"avg {avg_mbps:.1f} Mbit/s)",
            )
        if self.total != total:
            raise ValueError("incomplete replay checkpoint")


def encode_shard(arrays):
    buf = io.BytesIO()
    if len(arrays) == 7:
        keys = V2_KEYS
    elif len(arrays) == 4:
        keys = LEGACY_KEYS
    else:
        raise ValueError(f"expected 4 or 7 replay arrays, got {len(arrays)}")
    # Standard .npz format with fast deflate level 1 (3-5x less CPU/GIL overhead than default 6).
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for key, arr in zip(keys, arrays):
            with zf.open(f"{key}.npy", "w", force_zip64=True) as fh:
                np.lib.format.write_array(fh, np.asanyarray(arr), allow_pickle=False)
    return buf.getvalue()
