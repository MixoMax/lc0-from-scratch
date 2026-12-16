"""CPU self-play actor pool and batch collection."""

import multiprocessing as mp
import time
from queue import Empty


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
