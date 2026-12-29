"""CPU self-play actor pools (Python multiprocessing and Fortran OpenMP) and batch collection."""

import ctypes
import multiprocessing as mp
import threading
import time
from pathlib import Path
from queue import Empty, Queue

LIB_PATH = Path(__file__).resolve().with_name("bin") / "libbb_chess.so"
_LIB = None
_LIB_LOCK = threading.Lock()


def fortran_available():
    return LIB_PATH.is_file()


def load_fortran_lib():
    global _LIB
    with _LIB_LOCK:
        if _LIB is None:
            if not LIB_PATH.is_file():
                raise FileNotFoundError(
                    f"Missing Fortran library at {LIB_PATH}; run ./build.sh first"
                )
            lib = ctypes.CDLL(str(LIB_PATH))
            lib.f_init_engine.argtypes = []
            lib.f_init_engine.restype = None

            lib.f_pool_create.argtypes = [
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int64,
            ]
            lib.f_pool_create.restype = ctypes.c_void_p

            lib.f_pool_destroy.argtypes = [ctypes.c_void_p]
            lib.f_pool_destroy.restype = None

            lib.f_pool_step_slot.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int32),
            ]
            lib.f_pool_step_slot.restype = None

            lib.f_pool_accept_slot.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            lib.f_pool_accept_slot.restype = None

            lib.f_pool_finished_meta.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int32),
            ]
            lib.f_pool_finished_meta.restype = None

            lib.f_pool_copy_finished.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            lib.f_pool_copy_finished.restype = None

            # Optional v2 symbols (present after rebuilding with v2 Fortran backend).
            if hasattr(lib, "f_pool_create_v2"):
                lib.f_pool_create_v2.argtypes = [
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_float,
                    ctypes.c_float,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_int64,
                ]
                lib.f_pool_create_v2.restype = ctypes.c_void_p

            if hasattr(lib, "f_pool_set_v2_options"):
                lib.f_pool_set_v2_options.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_float,
                    ctypes.c_int32,
                    ctypes.c_float,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_float,
                    ctypes.c_int32,
                ]
                lib.f_pool_set_v2_options.restype = None

            if hasattr(lib, "f_pool_set_eval_cache"):
                lib.f_pool_set_eval_cache.argtypes = [ctypes.c_void_p, ctypes.c_int32]
                lib.f_pool_set_eval_cache.restype = None

            if hasattr(lib, "f_pool_bump_eval_gen"):
                lib.f_pool_bump_eval_gen.argtypes = [ctypes.c_void_p]
                lib.f_pool_bump_eval_gen.restype = None

            if hasattr(lib, "f_pool_accept_and_step_slot"):
                lib.f_pool_accept_and_step_slot.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_int32,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.POINTER(ctypes.c_int32),
                ]
                lib.f_pool_accept_and_step_slot.restype = None

            if hasattr(lib, "f_pool_accept_and_step_slot_nhwc"):
                lib.f_pool_accept_and_step_slot_nhwc.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_int32,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.POINTER(ctypes.c_int32),
                ]
                lib.f_pool_accept_and_step_slot_nhwc.restype = None

            if hasattr(lib, "f_pool_step_slot_nhwc"):
                lib.f_pool_step_slot_nhwc.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_int32,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.POINTER(ctypes.c_int32),
                ]
                lib.f_pool_step_slot_nhwc.restype = None

            if hasattr(lib, "f_pool_copy_finished_v2"):
                lib.f_pool_copy_finished_v2.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                ]
                lib.f_pool_copy_finished_v2.restype = None

            if hasattr(lib, "f_unpack_states_nhwc"):
                lib.f_unpack_states_nhwc.argtypes = [
                    ctypes.c_int32,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                ]
                lib.f_unpack_states_nhwc.restype = None

            # Optional V2 Winograd NN inference kernels
            if hasattr(lib, "f_v2_unpack_and_wino_stem"):
                lib.f_v2_unpack_and_wino_stem.argtypes = [
                    ctypes.c_int32,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_int32,
                ]
                lib.f_v2_unpack_and_wino_stem.restype = None

            if hasattr(lib, "f_v2_stem_epilogue"):
                lib.f_v2_stem_epilogue.argtypes = [
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_int32,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_int32,
                ]
                lib.f_v2_stem_epilogue.restype = None

            if hasattr(lib, "f_v2_mid_block"):
                lib.f_v2_mid_block.argtypes = [
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_int32,
                ]
                lib.f_v2_mid_block.restype = None

            if hasattr(lib, "f_v2_end_block"):
                lib.f_v2_end_block.argtypes = [
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_int32,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_int32,
                ]
                lib.f_v2_end_block.restype = None

            if hasattr(lib, "f_v2_heads_legal"):
                lib.f_v2_heads_legal.argtypes = [
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_int32,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_int32,
                ]
                lib.f_v2_heads_legal.restype = None

            if hasattr(lib, "f_v2_heads_full"):
                lib.f_v2_heads_full.argtypes = [
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_int32,
                ]
                lib.f_v2_heads_full.restype = None

            # Optional competitive single-tree UCI MCTS engine
            if hasattr(lib, "f_uci_create"):
                lib.f_uci_create.argtypes = []
                lib.f_uci_create.restype = ctypes.c_void_p

            if hasattr(lib, "f_uci_destroy"):
                lib.f_uci_destroy.argtypes = [ctypes.c_void_p]
                lib.f_uci_destroy.restype = None

            if hasattr(lib, "f_uci_new_game"):
                lib.f_uci_new_game.argtypes = [ctypes.c_void_p]
                lib.f_uci_new_game.restype = None

            if hasattr(lib, "f_uci_set_position"):
                lib.f_uci_set_position.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_char_p,
                    ctypes.c_int32,
                    ctypes.c_char_p,
                    ctypes.c_int32,
                ]
                lib.f_uci_set_position.restype = ctypes.c_int32

            if hasattr(lib, "f_uci_position_info"):
                lib.f_uci_position_info.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.c_char_p,
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.POINTER(ctypes.c_int32),
                ]
                lib.f_uci_position_info.restype = None

            if hasattr(lib, "f_uci_collect_batch"):
                lib.f_uci_collect_batch.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.POINTER(ctypes.c_int32),
                ]
                lib.f_uci_collect_batch.restype = None

            if hasattr(lib, "f_uci_accept_batch"):
                lib.f_uci_accept_batch.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                ]
                lib.f_uci_accept_batch.restype = None

            if hasattr(lib, "f_uci_best_move"):
                lib.f_uci_best_move.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_char_p,
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.c_char_p,
                    ctypes.POINTER(ctypes.c_int32),
                ]
                lib.f_uci_best_move.restype = None

            if hasattr(lib, "f_uci_root_stats"):
                lib.f_uci_root_stats.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_int32,
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.POINTER(ctypes.c_int32),
                ]
                lib.f_uci_root_stats.restype = None

            lib.f_init_engine()
            _LIB = lib
    return _LIB


def unpack_states_nhwc(packed_u8):
    """Unpack (n, 332) uint8 states into (n, 8, 8, 64) int8 NHWC planes.

    Uses Fortran f_unpack_states_nhwc when available, with a pure-NumPy fallback.
    Layout: channels 0..39 = 40 bitboards (0/1), 40..51 = 12 signed int8 scalars,
    52..63 = zero padding.
    """
    import numpy as np

    arr = np.ascontiguousarray(packed_u8, dtype=np.uint8)
    if arr.ndim == 1:
        arr = arr[None, :]
    n = arr.shape[0]
    out = np.empty((n, 8, 8, 64), dtype=np.int8)
    if n == 0:
        return out

    if fortran_available():
        try:
            lib = load_fortran_lib()
        except OSError:
            lib = None
        if lib is not None and hasattr(lib, "f_unpack_states_nhwc"):
            lib.f_unpack_states_nhwc(n, arr.ctypes.data, out.ctypes.data)
            return out

    # Pure-NumPy fallback matching encoding.py (<40Q12b).
    bits = np.unpackbits(arr[:, :320].reshape(n, 40, 8), axis=2, bitorder="little")
    out[:, :, :, :40] = bits.reshape(n, 40, 8, 8).transpose(0, 2, 3, 1).astype(np.int8)
    scalars = arr[:, 320:332].view(np.int8).reshape(n, 1, 1, 12)
    out[:, :, :, 40:52] = scalars
    out[:, :, :, 52:64] = 0
    return out


def collect(queue, actors, games, cap, gather_ms, timeout):
    messages = []
    try:
        messages.append(queue.get(timeout=timeout))
        until = time.monotonic() + gather_ms / 1000
        while len(messages) < actors and len(messages) * games < cap:
            messages.append(queue.get(timeout=max(0, until - time.monotonic())))
    except Empty:
        pass
    return messages


class Actors:
    def __init__(self, n, games, cfg, seeds):
        from encoding import MAX_LEGAL, STATE_BYTES
        from search import actor, shared_views

        self.games = games
        self.rows_per_slot = games
        ctx = mp.get_context("spawn")
        self.queue = ctx.Queue()
        self.procs, self.events, self.views = [], [], []
        self.raw = []
        try:
            for i in range(n):
                raw = (
                    ctx.RawArray("B", games * STATE_BYTES),
                    ctx.RawArray("H", games * MAX_LEGAL),
                    ctx.RawArray("f", games * (MAX_LEGAL + 1)),
                )
                event = ctx.Event()
                proc = ctx.Process(
                    target=actor,
                    args=(
                        i,
                        raw,
                        event,
                        self.queue,
                        games,
                        cfg["visits"],
                        cfg["plies"],
                        int(seeds[i]),
                    ),
                    daemon=True,
                    name=f"search-{i}",
                )
                proc.start()
                self.raw.append(raw)
                self.procs.append(proc)
                self.events.append(event)
                self.views.append(shared_views(raw, games))
        except BaseException:
            self.close()
            raise

    def notify_slot(self, slot):
        self.events[slot].set()

    def collect(self, cap, gather_ms, timeout):
        return collect(self.queue, len(self.procs), self.games, cap, gather_ms, timeout)

    def check(self):
        for proc in self.procs:
            if proc.exitcode is not None:
                raise RuntimeError(f"{proc.name} exited with code {proc.exitcode}")

    def close(self):
        for proc in self.procs:
            proc.terminate()
        for proc in self.procs:
            proc.join(5)
            if proc.is_alive():
                proc.kill()
                proc.join()
        self.queue.close()


class FortranActors:
    """Thread-backed OpenMP Fortran self-play pool exposing the Actors interface."""

    def __init__(
        self,
        n_slots,
        games,
        cfg,
        seeds,
        threads=1,
        leaves_per_game=1,
        fast_visits=None,
        full_prob=1.0,
        forced_playouts_k=0.0,
        nhwc_mode=False,
        v2=False,
        fast_early_stop=False,
        single_move_skip=False,
        resign_threshold=-2.0,
        resign_plies=4,
        resign_disable_prob=0.15,
        draw_adj_ply=0,
        draw_adj_halfmove=30,
        draw_adj_threshold=0.03,
        draw_adj_plies=10,
        eval_cache_mb=0,
    ):
        import numpy as np

        from encoding import MAX_LEGAL, STATE_BYTES

        visits = int(cfg["visits"])
        if visits > 32000:
            raise ValueError(f"visits must be <= 32000, got {visits}")
        fast_v = visits if fast_visits is None else int(fast_visits)
        if fast_v > 32000 or fast_v < 1:
            raise ValueError(f"fast_visits must be in 1..32000, got {fast_v}")
        leaves_per_game = int(leaves_per_game)
        if leaves_per_game < 1:
            raise ValueError(f"leaves_per_game must be >= 1, got {leaves_per_game}")

        use_v2 = bool(
            v2
            or nhwc_mode
            or leaves_per_game > 1
            or fast_v != visits
            or float(forced_playouts_k) > 0.0
        )

        self.n_slots = n_slots
        self.games = games
        self.leaves_per_game = leaves_per_game
        self.rows_per_slot = games * leaves_per_game
        self.nhwc_mode = bool(nhwc_mode)
        self.v2 = use_v2
        self._lib = load_fortran_lib()

        if use_v2:
            for sym in ("f_pool_create_v2", "f_pool_copy_finished_v2"):
                if not hasattr(self._lib, sym):
                    raise RuntimeError(
                        f"libbb_chess.so is missing {sym}; rebuild with ./build.sh"
                    )
        if self.nhwc_mode and not hasattr(self._lib, "f_pool_step_slot_nhwc"):
            raise RuntimeError(
                "libbb_chess.so is missing f_pool_step_slot_nhwc; rebuild with ./build.sh"
            )

        self.queue = Queue()
        self.events = [threading.Event() for _ in range(n_slots)]
        self._any_ready = threading.Event()
        self._ready_lock = threading.Lock()
        self._slot_ready = [False] * n_slots

        if self.nhwc_mode:
            self.views = [
                (
                    np.empty((self.rows_per_slot, 8, 8, 64), dtype=np.int8),
                    np.empty((self.rows_per_slot, MAX_LEGAL), dtype=np.uint16),
                    np.empty((self.rows_per_slot, MAX_LEGAL + 1), dtype=np.float32),
                )
                for _ in range(n_slots)
            ]
        else:
            self.views = [
                (
                    np.empty((self.rows_per_slot, STATE_BYTES), dtype=np.uint8),
                    np.empty((self.rows_per_slot, MAX_LEGAL), dtype=np.uint16),
                    np.empty((self.rows_per_slot, MAX_LEGAL + 1), dtype=np.float32),
                )
                for _ in range(n_slots)
            ]

        if use_v2:
            self._pool = self._lib.f_pool_create_v2(
                n_slots,
                games,
                visits,
                fast_v,
                float(full_prob),
                float(forced_playouts_k),
                leaves_per_game,
                int(cfg["plies"]),
                int(threads),
                int(seeds[0]),
            )
            if hasattr(self._lib, "f_pool_set_v2_options") and (
                fast_early_stop or single_move_skip or resign_threshold > -1.5 or draw_adj_ply > 0
            ):
                self._lib.f_pool_set_v2_options(
                    self._pool,
                    1 if fast_early_stop else 0,
                    1 if single_move_skip else 0,
                    float(resign_threshold),
                    int(resign_plies),
                    float(resign_disable_prob),
                    int(draw_adj_ply),
                    int(draw_adj_halfmove),
                    float(draw_adj_threshold),
                    int(draw_adj_plies),
                )
            if hasattr(self._lib, "f_pool_set_eval_cache") and int(eval_cache_mb) > 0:
                self._lib.f_pool_set_eval_cache(self._pool, int(eval_cache_mb))
        else:
            self._pool = self._lib.f_pool_create(
                n_slots,
                games,
                visits,
                int(cfg["plies"]),
                int(threads),
                int(seeds[0]),
            )
        self._stop = threading.Event()
        self._error = None
        self._thread = threading.Thread(target=self._run, daemon=True, name="fortran-selfplay")
        self._thread.start()

    def bump_eval_gen(self):
        """Invalidate per-thread Fortran NN eval caches in O(1) after a weight sync."""
        if self._pool and hasattr(self._lib, "f_pool_bump_eval_gen"):
            self._lib.f_pool_bump_eval_gen(self._pool)

    def notify_slot(self, slot):
        """Mark a slot's evaluator output buffer ready and wake the actor thread immediately."""
        with self._ready_lock:
            self._slot_ready[slot] = True
            self._any_ready.set()

    def _consume_ready(self, slot):
        with self._ready_lock:
            ready = self._slot_ready[slot] or self.events[slot].is_set()
            if ready:
                self._slot_ready[slot] = False
                self.events[slot].clear()
            return ready

    def _wait_any_ready(self, needs_accept, timeout=0.01):
        with self._ready_lock:
            for slot in range(self.n_slots):
                if needs_accept[slot] and (self._slot_ready[slot] or self.events[slot].is_set()):
                    return
            self._any_ready.clear()
        self._any_ready.wait(timeout=timeout)

    def _run(self):
        import numpy as np

        from encoding import STATE_BYTES

        widest = ctypes.c_int32()
        searched = ctypes.c_int32()
        n_fin = ctypes.c_int32()
        nr = ctypes.c_int32()
        w = ctypes.c_int32()
        cap = ctypes.c_int32()
        needs_accept = [False] * self.n_slots
        step_fn = self._lib.f_pool_step_slot_nhwc if self.nhwc_mode else self._lib.f_pool_step_slot
        fused_fn = (
            getattr(self._lib, "f_pool_accept_and_step_slot_nhwc", None)
            if self.nhwc_mode
            else getattr(self._lib, "f_pool_accept_and_step_slot", None)
        )

        try:
            while not self._stop.is_set():
                progressed = False
                for slot in range(self.n_slots):
                    if self._stop.is_set():
                        break
                    xs, ids, ans = self.views[slot]
                    if needs_accept[slot]:
                        if not self._consume_ready(slot):
                            continue
                        if fused_fn is not None:
                            fused_fn(
                                self._pool,
                                slot,
                                ans.ctypes.data,
                                xs.ctypes.data,
                                ids.ctypes.data,
                                ctypes.byref(widest),
                                ctypes.byref(searched),
                                ctypes.byref(n_fin),
                            )
                            needs_accept[slot] = False
                        else:
                            self._lib.f_pool_accept_slot(self._pool, slot, ans.ctypes.data)
                            needs_accept[slot] = False
                            step_fn(
                                self._pool,
                                slot,
                                xs.ctypes.data,
                                ids.ctypes.data,
                                ctypes.byref(widest),
                                ctypes.byref(searched),
                                ctypes.byref(n_fin),
                            )
                    else:
                        step_fn(
                            self._pool,
                            slot,
                            xs.ctypes.data,
                            ids.ctypes.data,
                            ctypes.byref(widest),
                            ctypes.byref(searched),
                            ctypes.byref(n_fin),
                        )
                    finished = []
                    for g in range(n_fin.value):
                        self._lib.f_pool_finished_meta(
                            self._pool,
                            slot,
                            g,
                            ctypes.byref(nr),
                            ctypes.byref(w),
                            ctypes.byref(cap),
                        )
                        n_rows, width = nr.value, w.value
                        st = np.empty((n_rows, STATE_BYTES), dtype=np.uint8)
                        f_ids = np.empty((n_rows, width), dtype=np.uint16)
                        vis = np.empty((n_rows, width), dtype=np.uint16)
                        wdl = np.empty((n_rows, 3), dtype=np.float32)
                        if self.v2:
                            q_root = np.empty(n_rows, dtype=np.float32)
                            moves_left = np.empty(n_rows, dtype=np.uint16)
                            flags = np.empty(n_rows, dtype=np.uint8)
                            self._lib.f_pool_copy_finished_v2(
                                self._pool,
                                slot,
                                g,
                                st.ctypes.data,
                                f_ids.ctypes.data,
                                vis.ctypes.data,
                                wdl.ctypes.data,
                                q_root.ctypes.data,
                                moves_left.ctypes.data,
                                flags.ctypes.data,
                            )
                            finished.append(
                                (st, f_ids, vis, wdl, bool(cap.value), q_root, moves_left, flags)
                            )
                        else:
                            self._lib.f_pool_copy_finished(
                                self._pool,
                                slot,
                                g,
                                st.ctypes.data,
                                f_ids.ctypes.data,
                                vis.ctypes.data,
                                wdl.ctypes.data,
                            )
                            finished.append((st, f_ids, vis, wdl, bool(cap.value)))
                    needs_accept[slot] = True
                    self.queue.put((slot, widest.value, searched.value, finished))
                    progressed = True

                if not progressed and not self._stop.is_set():
                    self._wait_any_ready(needs_accept, timeout=0.01)
        except BaseException as exc:
            self._error = exc

    def collect(self, cap, gather_ms, timeout):
        return collect(self.queue, self.n_slots, self.rows_per_slot, cap, gather_ms, timeout)

    def check(self):
        if self._error is not None:
            raise self._error
        if not self._thread.is_alive():
            raise RuntimeError("fortran self-play worker exited unexpectedly")

    def close(self):
        self._stop.set()
        with self._ready_lock:
            for i in range(self.n_slots):
                self._slot_ready[i] = True
                self.events[i].set()
            self._any_ready.set()
        if self._thread.is_alive():
            self._thread.join(timeout=10)
        if self._pool:
            self._lib.f_pool_destroy(self._pool)
            self._pool = None
