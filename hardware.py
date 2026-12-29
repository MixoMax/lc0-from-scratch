"""Hardware probes are disposable. A resumed model keeps all learned state."""

import copy
import os
import re
import statistics
import time
from pathlib import Path

import psutil

from encoding import N_ACTIONS, STATE_BYTES
from status import status_phase

GIB = 1024**3

PRESETS = {
    "v5e": {
        "arch": "v2",
        "width": 256,
        "blocks": 12,
        "infer_batch": 2048,
        "batch": 2048,
        "k_steps": 8,
        "leaves_per_game": 4,
        "n_slots": 4,
        "games_per_actor": 512,
        "visits": 400,
        "fast_visits": 64,
        "full_prob": 0.25,
        "forced_playouts_k": 2.0,
        "q_weight": 0.3,
        "ema_decay": 0.995,
        "capacity": 2000000,
        "warm_rows": 16384,
        "reuse": 4,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "decay_steps": 500000,
        "plies": 192,
        "seed": 1234,
    },
    "v6e": {
        "arch": "v2",
        "width": 256,
        "blocks": 20,
        "infer_batch": 2048,
        "batch": 4096,
        "k_steps": 16,
        "leaves_per_game": 4,
        "n_slots": 3,
        "games_per_actor": 512,
        "visits": 600,
        "fast_visits": 100,
        "full_prob": 0.25,
        "forced_playouts_k": 2.0,
        "q_weight": 0.3,
        "ema_decay": 0.995,
        "capacity": 4000000,
        "warm_rows": 32768,
        "reuse": 4,
        "lr": 1.2e-3,
        "weight_decay": 1e-4,
        "decay_steps": 500000,
        "plies": 192,
        "seed": 1234,
    },
    "legacy": {
        "arch": "v1",
        "width": 96,
        "blocks": 8,
        "batch": 512,
        "visits": 128,
        "fast_visits": 128,
        "full_prob": 1.0,
        "forced_playouts_k": 0.0,
        "q_weight": 0.0,
        "leaves_per_game": 1,
        "k_steps": 1,
        "ema_decay": 0.0,
        "capacity": 1000000,
        "warm_rows": 4096,
        "reuse": 4,
        "lr": 0.05,
        "weight_decay": 1e-4,
        "decay_steps": 500000,
        "plies": 192,
        "seed": 1234,
    },
}


def tpu_in_use_error(exc):
    """Return an actionable RuntimeError if exc indicates the TPU is locked, else None."""
    msg = str(exc)
    low = msg.lower()
    if (
        "already in use by process" not in low
        and "tpu is already in use" not in low
        and "libtpu_lockfile" not in low
    ):
        return None
    m = re.search(r"pid\s+(\d+)", msg, re.IGNORECASE)
    pid = int(m.group(1)) if m else None
    cmdline = ""
    if pid is not None:
        try:
            raw = Path(f"/proc/{pid}/cmdline").read_text(encoding="utf-8", errors="replace")
            cmdline = raw.replace("\x00", " ").strip()
        except OSError:
            cmdline = ""

    if pid == os.getpid():
        hint = (
            f"Another TPU library inside this same process (PID {pid}) loaded libtpu.so "
            "before JAX (for example PyTorch's torch_tpu backend autoloading). "
            "Set TORCH_DEVICE_BACKEND_AUTOLOAD=0 before importing torch."
        )
    elif cmdline and any(tok in cmdline.lower() for tok in ("ipykernel", "colab_kernel", "jupyter")):
        hint = (
            f"The Colab/Jupyter notebook kernel (PID {pid}) is holding the exclusive TPU lock "
            "(for example from calling jax.devices() directly in a notebook cell). "
            "Restart the runtime (Runtime -> Restart session) before running train.py."
        )
    elif pid is not None:
        proc_desc = f"Process {pid} ({cmdline})" if cmdline else f"Process {pid}"
        hint = (
            f"{proc_desc} is holding the exclusive TPU lock. "
            f"Inspect it with `ps -fp {pid}`, stop it with `kill {pid}` "
            "(or restart the Colab runtime), and remove /tmp/libtpu_lockfile only if "
            "that process is no longer running."
        )
    else:
        hint = (
            "Check which process holds the TPU with `lsof -w /dev/accel0`, "
            "restart the Colab runtime, or remove a stale /tmp/libtpu_lockfile if no process is using it."
        )
    return RuntimeError(f"{msg}\n{hint}")


def detect_tpu_profile():
    """Return TPU preset metadata via JAX if available, or None otherwise."""
    try:
        import jax
    except Exception:
        return None
    try:
        devs = jax.devices()
    except Exception as exc:
        err = tpu_in_use_error(exc)
        if err is not None:
            raise err from exc
        return None
    tpu_devs = [d for d in devs if getattr(d, "platform", "") == "tpu"]
    if not tpu_devs:
        return None
    kind = str(getattr(tpu_devs[0], "device_kind", "") or "")
    low = kind.lower()
    if "v6" in low or "trillium" in low:
        preset = "v6e"
    elif "v5" in low:
        preset = "v5e"
    else:
        preset = "v5e"
    return {
        "preset": preset,
        "device_kind": kind,
        "device_count": len(tpu_devs),
        "is_tpu": True,
    }


def number(path):
    try:
        return int(Path(path).read_text().strip())
    except (OSError, ValueError):
        return None


def host_limits():
    cpu = len(os.sched_getaffinity(0))
    ram = psutil.virtual_memory().available
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            cpu = min(cpu, max(1, int(quota) // int(period)))
    except OSError:
        quota = number("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
        period = number("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
        if quota and quota > 0 and period:
            cpu = min(cpu, max(1, quota // period))
    for limit, usage in (
        ("memory.max", "memory.current"),
        ("memory/memory.limit_in_bytes", "memory/memory.usage_in_bytes"),
    ):
        cap = number("/sys/fs/cgroup/" + limit)
        used = number("/sys/fs/cgroup/" + usage)
        if cap is not None and used is not None:
            ram = min(ram, max(0, cap - used))
    return cpu, ram


def cpu_supports_bf16():
    """Return True only when the CPU advertises native hardware BF16 instructions."""
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
        for line in cpuinfo.splitlines():
            if line.startswith(("flags", "Features")):
                _, _, rhs = line.partition(":")
                tokens = set(rhs.lower().split())
                if tokens & {"avx512_bf16", "amx_bf16", "bf16"}:
                    return True
                return False
        return False
    except OSError:
        return False


def configure_device(name, dtype):
    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    import torch

    if name == "tpu":
        if dtype not in ("auto", "bf16", "fp32"):
            raise ValueError("TPU training supports --dtype bf16 or fp32")
        os.environ.setdefault("PJRT_DEVICE", "TPU")
        import torch_xla
        import torch_xla.runtime as xr

        if xr.device_type() != "TPU":
            raise RuntimeError("Select a TPU runtime and set PJRT_DEVICE=TPU")
        return torch_xla.device(), torch.float32 if dtype == "fp32" else torch.bfloat16
    device = torch.device(name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable. Install a compatible PyTorch GPU image, or use --device cpu for a smoke test."
            )
        major, _ = torch.cuda.get_device_capability(device)
        if dtype == "auto":
            dtype = (
                "bf16"
                if major >= 8 and torch.cuda.is_bf16_supported()
                else ("fp16" if major >= 7 else "fp32")
            )
        if dtype == "bf16" and (major < 8 or not torch.cuda.is_bf16_supported()):
            raise ValueError("native BF16 is unavailable on this GPU")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        # Variable inference and legal-policy widths make per-shape exhaustive search expensive.
        torch.backends.cudnn.benchmark = False
        try:
            (torch.ones((8, 8), device=device) @ torch.ones((8, 8), device=device)).sum().item()
        except RuntimeError as exc:
            raise RuntimeError(
                "PyTorch could not execute on this GPU; check the wheel architecture and driver"
            ) from exc
    elif device.type == "cpu":
        if dtype == "auto":
            dtype = "bf16" if cpu_supports_bf16() else "fp32"
        elif dtype not in ("bf16", "fp32"):
            raise ValueError("CPU mode supports --dtype bf16 or fp32")
    return device, {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]


def amp(device, dtype):
    import torch

    return torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32)


def probe(net, device, dtype, training, limit):
    """Measure candidate sizes using real layers, packed inputs, and both heads."""
    import torch

    from network import legal_logits

    label = "train microbatch" if training else "inference batch"
    with status_phase(
        "hardware", f"probing optimal {label} on {device} (limit={limit})"
    ) as ph:
        best_n, best_rate = None, 0
        model = copy.deepcopy(net).train(training)
        sizes = [2**i for i in range(limit.bit_length()) if 2**i <= limit]
        sizes = [n for n in sizes if n >= min(16, limit)]

        def run(model, x, ids):
            model.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(training), amp(device, dtype):
                p, v = model(x)
                z = legal_logits(p, ids)
                if training:
                    loss = -z.log_softmax(1)[:, 0].mean() - v.float().log_softmax(1)[:, 0].mean()
                else:
                    torch.cat((z.softmax(1), v.float().softmax(1)), 1).cpu()
            if training:
                loss.backward()

        for n in sizes:
            try:
                x = torch.randint(0, 256, (n, STATE_BYTES), device=device, dtype=torch.uint8)
                ids = torch.randint(N_ACTIONS, (n, 48), device=device)
                run(model, x, ids)
                torch.cuda.synchronize()
                times = []
                for _ in range(3):
                    t = time.perf_counter()
                    run(model, x, ids)
                    torch.cuda.synchronize()
                    times.append(time.perf_counter() - t)
                rate = n / statistics.median(times)
                if rate > best_rate * 1.025:
                    best_n, best_rate = n, rate
            except torch.cuda.OutOfMemoryError:
                break
        del model
        torch.cuda.empty_cache()
        if best_n is None:
            raise RuntimeError(
                "insufficient GPU memory for calibration; reduce the model or set a smaller explicit batch"
            )
        ph.done_detail = f"batch={best_n}, {best_rate:.0f} pos/s"
    print(
        f"probe {'train' if training else 'inference'} batch={best_n} synthetic_positions/s={best_rate:.0f}",
        flush=True,
    )
    return best_n


def layout(args, cfg, net, device, dtype, engine="python"):
    import torch

    cpu, ram = host_limits()
    gpu = device.type == "cuda"
    free = torch.cuda.mem_get_info(device)[0] if gpu else 0
    effective = cfg["batch"]
    tpu = device.type == "xla"
    if tpu:
        micro = args.microbatch or min(256, effective)
    else:
        micro = args.microbatch or (
            probe(net, device, dtype, True, effective) if gpu else min(8, effective)
        )
    if micro > effective or effective % micro:
        raise ValueError("--microbatch must divide the checkpoint's effective batch")
    max_infer = 1024 if free >= 32 * GIB else 512
    default_infer = int(cfg.get("infer_batch", 1024)) if tpu else 16
    infer = args.inference_batch or (probe(net, device, dtype, False, max_infer) if gpu else default_infer)
    # Replay uses ~1377 B/row (rounded to 1400 B/row) plus a modest overhead margin.
    available = ram - 1.15 * cfg["capacity"] * 1400 - (400 << 20)
    if available < 64 << 20:
        raise RuntimeError(
            f"insufficient free host RAM ({ram / GIB:.1f} GiB) for replay capacity "
            f"{cfg['capacity']:,}; reduce --capacity on a new run"
        )
    if engine == "fortran":
        threads = getattr(args, "threads", None) or cpu
        actors = args.actors or int(cfg.get("n_slots", 3))
        default_games = int(cfg.get("games_per_actor", min(1024, infer))) if tpu else min(1024, infer)
        games = args.games_per_actor or default_games
        game_bytes = max(512, 2 * cfg["visits"] + 64) * 36 * 24 + cfg["plies"] * 1400 + 32768
        if args.games_per_actor is None:
            games = max(1, min(games, int(available * 0.6 / actors / game_bytes)))
    else:
        threads = 1
        actors = args.actors or min(
            48 if gpu or tpu else 2, max(1, cpu - 2), max(1, int(available // (200 << 20)))
        )
        games = args.games_per_actor or min(
            128 if gpu or tpu else 8, max(4, (3 * infer + actors - 1) // actors)
        )
        game_bytes = (cfg["visits"] + 1) * 6500 + cfg["plies"] * 650
        if args.games_per_actor is None:
            games = max(1, min(games, int(available * 0.6 / actors / game_bytes)))
    gpu_name = torch.cuda.get_device_name(device) if gpu else ("TPU" if tpu else "CPU")
    vram = f"{free / GIB:.1f}" if gpu else "n/a"
    print(
        f"hardware={gpu_name} cuda={torch.version.cuda} dtype={dtype} engine={engine} threads={threads} "
        f"cpu_quota={cpu} ram_free_GiB={ram / GIB:.1f} vram_free_GiB={vram} actors={actors} games/actor={games} "
        f"parallel_games={actors * games} inference_cap={infer} microbatch={micro} effective_batch={effective}",
        flush=True,
    )
    return actors, games, infer, micro


def cpu_benchmark_layout(args, cfg, engine="python"):
    cpu, ram = host_limits()
    available = ram - (400 << 20)
    if available < 64 << 20:
        raise RuntimeError("insufficient free host RAM for CPU benchmark")
    cap = args.inference_batch or 512
    if engine == "fortran":
        threads = getattr(args, "threads", None) or cpu
        actors = args.actors or 3
        games = args.games_per_actor or min(1024, cap)
        game_bytes = max(512, 2 * cfg["visits"] + 64) * 36 * 24 + cfg["plies"] * 1400 + 32768
        if args.games_per_actor is None:
            games = max(1, min(games, int(available * 0.6 / actors / game_bytes)))
    else:
        threads = 1
        actors = args.actors or min(
            64, max(1, cpu - (2 if cpu > 4 else 1)), max(1, int(available // (200 << 20)))
        )
        games = args.games_per_actor or min(128, max(8, (3 * cap + actors - 1) // actors))
        game_bytes = (cfg["visits"] + 1) * 6500 + cfg["plies"] * 650
        if args.games_per_actor is None:
            games = max(1, min(games, int(available * 0.6 / actors / game_bytes)))
    print(
        f"hardware=CPU-benchmark engine={engine} threads={threads} cpu_quota={cpu} "
        f"ram_free_GiB={ram / GIB:.1f} actors={actors} games/actor={games} "
        f"parallel_games={actors * games} inference_cap={cap}",
        flush=True,
    )
    return actors, games, cap


class Utilization:
    """Average NVML device-busy samples over each reporting interval."""

    def __init__(self, device):
        import threading

        self.values = []
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = None
        if device is not None and getattr(device, "type", None) == "cuda":
            self.thread = threading.Thread(target=self._run, args=(device,), daemon=True)
            self.thread.start()

    def _run(self, device):
        import torch

        while not self.stop.is_set():
            try:
                pct = torch.cuda.utilization(device)
            except (RuntimeError, ImportError, OSError, AttributeError) as exc:
                print(
                    f"GPU utilization telemetry unavailable ({type(exc).__name__}); throughput counters remain active",
                    flush=True,
                )
                return
            with self.lock:
                self.values.append(pct)
            self.stop.wait(1)

    def mean(self):
        with self.lock:
            result = round(sum(self.values) / len(self.values), 1) if self.values else None
            self.values.clear()
        return result

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=2)
