"""Lightweight startup status logging and thread-safe progress bar (stdlib only)."""

from collections import deque
from contextlib import contextmanager
import sys
import threading
import time


def format_duration(seconds):
    """Format elapsed duration in seconds cleanly."""
    seconds = max(0.0, float(seconds))
    if seconds < 60.0:
        return f"{seconds:.2f}s"
    mins, secs = divmod(seconds, 60.0)
    return f"{seconds:.1f}s ({int(mins)}m{secs:04.1f}s)"


def format_clock(seconds):
    """Format seconds as MM:SS or H:MM:SS."""
    total = max(0, int(round(float(seconds))))
    hours, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def format_bytes(num_bytes):
    """Format byte counts in human-readable binary units."""
    val = max(0.0, float(num_bytes))
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if val < 1024.0 or unit == "TiB":
            if unit == "B":
                return f"{int(round(val))} B"
            return f"{val:.2f} {unit}" if unit in ("GiB", "TiB") else f"{val:.1f} {unit}"
        val /= 1024.0
    return f"{val:.2f} TiB"


def bytes_to_mbps(num_bytes, elapsed_s):
    """Convert byte throughput to decimal megabits per second (Mbit/s)."""
    if elapsed_s <= 1e-6:
        return 0.0
    return (float(num_bytes) * 8.0) / 1e6 / float(elapsed_s)


def log_status(category, message, *, stream=None):
    """Write a flushed `[category] message` status line."""
    out = sys.stdout if stream is None else stream
    out.write(f"[{category}] {message}\n")
    out.flush()


class _PhaseState:
    __slots__ = ("done_detail",)

    def __init__(self):
        self.done_detail = None


@contextmanager
def status_phase(category, action, *, detail=None, stream=None):
    """Log start and completion (or failure) timing around a startup step."""
    start = time.monotonic()
    if detail:
        log_status(category, f"{action} ({detail})...", stream=stream)
    else:
        log_status(category, f"{action}...", stream=stream)
    state = _PhaseState()
    try:
        yield state
    except BaseException as exc:
        dt = time.monotonic() - start
        log_status(
            category,
            f"failed {action} after {format_duration(dt)}: {type(exc).__name__}: {exc}",
            stream=stream,
        )
        raise
    else:
        dt = time.monotonic() - start
        suffix = f" ({state.done_detail})" if state.done_detail else ""
        log_status(category, f"finished {action} in {format_duration(dt)}{suffix}", stream=stream)


class ProgressBar:
    """Thread-safe tqdm-style progress bar reporting throughput in Mbit/s."""

    _WINDOW_S = 5.0
    _SAMPLE_STEP_S = 0.2

    def __init__(
        self,
        category,
        label,
        *,
        total_items=None,
        total_bytes=None,
        unit="items",
        bar_width=24,
        tty_interval=0.2,
        non_tty_interval=3.0,
        stream=None,
    ):
        self.category = category
        self.label = label
        self.total_items = int(total_items) if total_items is not None else None
        self.total_bytes = int(total_bytes) if total_bytes is not None else None
        self.unit = unit
        self.bar_width = max(8, int(bar_width))
        self.tty_interval = float(tty_interval)
        self.non_tty_interval = float(non_tty_interval)
        self._stream = sys.stdout if stream is None else stream
        self._is_tty = bool(getattr(self._stream, "isatty", lambda: False)())
        enc = (getattr(self._stream, "encoding", None) or "utf-8").lower()
        if "utf" in enc:
            self._fill_ch, self._empty_ch = "█", "░"
        else:
            self._fill_ch, self._empty_ch = "#", "-"

        now = time.monotonic()
        self.start_time = now
        self._last_render = now
        self._rendered = False
        self._finished = False
        self._final_elapsed = 0.0
        self._final_mbps = 0.0

        self.items_done = 0
        self.bytes_done = 0
        self.extra_text = None
        self._samples = deque([(now, 0)])
        self._lock = threading.Lock()

    def _record_sample_locked(self, now):
        if now - self._samples[-1][0] >= self._SAMPLE_STEP_S:
            self._samples.append((now, self.bytes_done))
        cutoff = now - self._WINDOW_S
        while len(self._samples) > 1 and self._samples[0][0] < cutoff:
            self._samples.popleft()

    def _rate_mbps_locked(self, now):
        if self._finished:
            return self._final_mbps
        t0, b0 = self._samples[0]
        dt = now - t0
        if dt > 1e-3:
            return bytes_to_mbps(max(0, self.bytes_done - b0), dt)
        return bytes_to_mbps(self.bytes_done, now - self.start_time)

    def _fraction_locked(self):
        if self.total_bytes is not None and self.total_bytes > 0:
            return min(1.0, max(0.0, self.bytes_done / self.total_bytes))
        if self.total_items is not None and self.total_items > 0:
            return min(1.0, max(0.0, self.items_done / self.total_items))
        return None

    def _eta_locked(self, elapsed, frac):
        if frac is None or frac <= 0.0 or frac >= 1.0 or elapsed <= 0.1:
            return None
        return elapsed * (1.0 - frac) / frac

    def _format_line_locked(self, now, *, final=False):
        elapsed = self._final_elapsed if self._finished else max(0.0, now - self.start_time)
        frac = 1.0 if (final and (self.total_bytes or self.total_items)) else self._fraction_locked()
        if final and self.total_items is not None and self.items_done < self.total_items:
            frac = self._fraction_locked()
        if final and self.total_bytes is not None and self.bytes_done < self.total_bytes:
            frac = self._fraction_locked()

        parts = []
        if frac is not None:
            filled = int(round(frac * self.bar_width))
            filled = max(0, min(self.bar_width, filled))
            bar = self._fill_ch * filled + self._empty_ch * (self.bar_width - filled)
            pct = frac * 100.0
            header = f"[{self.category}] {self.label}: [{bar}] {pct:5.1f}%"
        else:
            header = f"[{self.category}] {self.label}:"

        if self.total_items is not None:
            parts.append(f"{self.items_done}/{self.total_items} {self.unit}")
        elif self.items_done > 0:
            parts.append(f"{self.items_done} {self.unit}")

        if self.total_bytes is not None:
            parts.append(f"{format_bytes(self.bytes_done)}/{format_bytes(self.total_bytes)}")
        elif self.bytes_done > 0:
            parts.append(format_bytes(self.bytes_done))

        if self.bytes_done > 0 or self.total_bytes is not None:
            mbps = self._rate_mbps_locked(now)
            parts.append(f"{mbps:.1f} Mbit/s")

        if self.extra_text:
            parts.append(self.extra_text)

        eta = None if final else self._eta_locked(elapsed, frac)
        if eta is not None:
            parts.append(f"{format_clock(elapsed)}<{format_clock(eta)}")
        else:
            parts.append(format_clock(elapsed))

        return f"{header} | {' | '.join(parts)}"

    def _render_locked(self, now, *, final=False):
        line = self._format_line_locked(now, final=final)
        if self._is_tty:
            self._stream.write(f"\r{line}\033[K")
            if final:
                self._stream.write("\n")
        else:
            self._stream.write(f"{line}\n")
        self._stream.flush()
        self._rendered = True
        self._last_render = now

    def _maybe_render_locked(self, now):
        if self._finished:
            return
        if self._is_tty:
            if not self._rendered or (now - self._last_render) >= self.tty_interval:
                self._render_locked(now, final=False)
        else:
            wait = self.non_tty_interval if self._rendered else min(1.0, self.non_tty_interval)
            if (now - self._last_render) >= wait:
                self._render_locked(now, final=False)

    def add_bytes(self, n):
        if not n:
            return
        now = time.monotonic()
        with self._lock:
            self.bytes_done += int(n)
            self._record_sample_locked(now)
            self._maybe_render_locked(now)

    def add_items(self, n=1, *, extra=None):
        now = time.monotonic()
        with self._lock:
            self.items_done += int(n)
            if extra is not None:
                self.extra_text = str(extra)
            self._record_sample_locked(now)
            self._maybe_render_locked(now)

    def update(self, *, items=0, nbytes=0, extra=None):
        now = time.monotonic()
        with self._lock:
            if items:
                self.items_done += int(items)
            if nbytes:
                self.bytes_done += int(nbytes)
            if extra is not None:
                self.extra_text = str(extra)
            self._record_sample_locked(now)
            self._maybe_render_locked(now)

    def log(self, message):
        """Write a message without corrupting an active TTY progress bar."""
        now = time.monotonic()
        with self._lock:
            if self._is_tty and self._rendered and not self._finished:
                self._stream.write("\r\033[K")
            self._stream.write(f"{message}\n")
            if self._is_tty and self._rendered and not self._finished:
                line = self._format_line_locked(now, final=False)
                self._stream.write(f"\r{line}\033[K")
            self._stream.flush()

    def finish(self):
        """Finalize the progress bar idempotently and return (elapsed_s, avg_mbps)."""
        now = time.monotonic()
        with self._lock:
            if self._finished:
                return self._final_elapsed, self._final_mbps
            self._final_elapsed = max(0.0, now - self.start_time)
            self._final_mbps = bytes_to_mbps(self.bytes_done, self._final_elapsed)
            self._finished = True
            if self._rendered or self._final_elapsed >= 1.0:
                self._render_locked(now, final=True)
            return self._final_elapsed, self._final_mbps

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None:
            with self._lock:
                if self._is_tty and self._rendered and not self._finished:
                    self._stream.write("\n")
                    self._stream.flush()
                self._final_elapsed = max(0.0, time.monotonic() - self.start_time)
                self._final_mbps = bytes_to_mbps(self.bytes_done, self._final_elapsed)
                self._finished = True
            return False
        self.finish()
        return False
