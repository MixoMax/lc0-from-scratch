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

            lib.f_init_engine()
            _LIB = lib
    return _LIB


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

    def __init__(self, n_slots, games, cfg, seeds, threads=1):
        import numpy as np

        from encoding import MAX_LEGAL, STATE_BYTES

        self.n_slots = n_slots
        self.games = games
        self._lib = load_fortran_lib()
        self.queue = Queue()
        self.events = [threading.Event() for _ in range(n_slots)]
        self.views = [
            (
                np.empty((games, STATE_BYTES), dtype=np.uint8),
                np.empty((games, MAX_LEGAL), dtype=np.uint16),
                np.empty((games, MAX_LEGAL + 1), dtype=np.float32),
            )
            for _ in range(n_slots)
        ]
        self._pool = self._lib.f_pool_create(
            n_slots, games, cfg["visits"], cfg["plies"], threads, int(seeds[0])
        )
        self._stop = threading.Event()
        self._error = None
        self._thread = threading.Thread(target=self._run, daemon=True, name="fortran-selfplay")
        self._thread.start()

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

        try:
            while not self._stop.is_set():
                progressed = False
                for slot in range(self.n_slots):
                    if self._stop.is_set():
                        break
                    if needs_accept[slot]:
                        if not self.events[slot].is_set():
                            continue
                        self.events[slot].clear()
                        self._lib.f_pool_accept_slot(
                            self._pool, slot, self.views[slot][2].ctypes.data
                        )
                        needs_accept[slot] = False

                    xs, ids, _ = self.views[slot]
                    self._lib.f_pool_step_slot(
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
                    # Wait briefly on the oldest pending slot before re-scanning.
                    for slot in range(self.n_slots):
                        if needs_accept[slot]:
                            self.events[slot].wait(timeout=0.01)
                            break
        except BaseException as exc:
            self._error = exc

    def collect(self, cap, gather_ms, timeout):
        return collect(self.queue, self.n_slots, self.games, cap, gather_ms, timeout)

    def check(self):
        if self._error is not None:
            raise self._error
        if not self._thread.is_alive():
            raise RuntimeError("fortran self-play worker exited unexpectedly")

    def close(self):
        self._stop.set()
        for ev in self.events:
            ev.set()
        if self._thread.is_alive():
            self._thread.join(timeout=10)
        if self._pool:
            self._lib.f_pool_destroy(self._pool)
            self._pool = None
