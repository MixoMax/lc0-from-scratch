"""Uniform ring buffer, with immutable incremental shards for persistence."""

import io

import numpy as np

from encoding import MAX_LEGAL, N_ACTIONS, STATE_BYTES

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
        end = self.total + n
        take = min(n, self.capacity)
        idx = np.arange(end - take, end) % self.capacity
        width = actions.shape[1]
        wdl_tail = wdl[-take:]
        self.states[idx] = states[-take:]
        self.actions[idx, :width] = actions[-take:]
        self.actions[idx, width:] = N_ACTIONS
        self.visits[idx, :width] = visits[-take:]
        self.visits[idx, width:] = 0
        self.wdl[idx] = wdl_tail
        self.width[idx] = width
        if q_root is None:
            self.q_root[idx] = (wdl_tail[:, 0] - wdl_tail[:, 2]).astype(np.float32)
        else:
            self.q_root[idx] = q_root[-take:]
        if moves_left is None:
            self.moves_left[idx] = 0
        else:
            self.moves_left[idx] = moves_left[-take:]
        if flags is None:
            self.flags[idx] = 1
        else:
            self.flags[idx] = flags[-take:]
        self.total = end
        self.size = min(self.capacity, self.size + n)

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
        for lo, hi, sha in refs:
            if hi <= start:
                continue
            if max(lo, start) != self.total:
                raise ValueError("noncontiguous replay checkpoint")
            with np.load(directory / sha, allow_pickle=False) as data:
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
    np.savez_compressed(buf, **dict(zip(keys, arrays)))
    return buf.getvalue()
