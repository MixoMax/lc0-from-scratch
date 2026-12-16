"""Replay ingestion, optimizer updates, and checkpoint persistence."""

import math

import numpy as np


def update(model, optimizer, scaler, replay, rng, cfg, micro, device, dtype, step):
    import torch

    from hardware import amp
    from network import legal_logits

    batch = cfg["batch"]
    fraction = min(1.0, max(0, step - 100) / cfg["decay_steps"])
    lr = cfg["lr"] * min(1.0, (step + 1) / 100) * (0.1 + 0.45 * (1 + math.cos(math.pi * fraction)))
    optimizer.param_groups[0]["lr"] = lr
    tpu = device.type == "xla"
    states, actions, counts, outcomes = replay.sample(rng, batch, full_width=tpu)
    optimizer.zero_grad(set_to_none=True)
    loss_sum = torch.zeros((), device=device)
    packed, legal, visits, result = (
        torch.as_tensor(a, device=device, dtype=dt)
        for a, dt in (
            (states, torch.uint8),
            (actions, torch.long),
            (counts, torch.float32),
            (outcomes, torch.float32),
        )
    )
    for start in range(0, batch, micro):
        take = slice(start, start + micro)
        x, ids, n, z = packed[take], legal[take], visits[take], result[take]
        with amp(device, dtype):
            p, v = model(x)
            pi = n / n.sum(1, keepdim=True)
            pol = -(pi * legal_logits(p, ids).log_softmax(1)).sum(1).mean()
            val = -(z * v.float().log_softmax(1)).sum(1).mean()
            loss = (pol + val) * (micro / batch)
        scaler.scale(loss).backward()
        loss_sum += loss.detach()
    scaler.unscale_(optimizer)
    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=not tpu and not scaler.is_enabled()
    )
    if tpu:
        import torch_xla

        # Check both scalars in one transfer, before committing an optimizer step.
        summary = torch.stack((loss_sum, grad_norm))
        torch_xla.sync()
        loss_value, norm_value = summary.cpu().tolist()
        if not math.isfinite(loss_value) or not math.isfinite(norm_value):
            raise FloatingPointError("nonfinite training loss or gradient norm")
    old = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    if tpu:
        torch_xla.sync()
        return loss_value, True  # BF16 and FP32 run with the scaler disabled.
    return loss_sum.item(), scaler.get_scale() >= old


class BaseLearner:
    """Consumer of completed self-play games."""

    def ingest(self, finished):
        raise NotImplementedError

    @property
    def can_train(self):
        return False

    def train_step(self):
        return None, False, False

    def poll(self, wait=False):
        return True

    def maybe_save(self, now, checkpoint_minutes):
        return False

    def save(self):
        return True

    def close(self):
        pass


class LocalTorchLearner(BaseLearner):
    """Local replay buffer, PyTorch optimizer, and checkpoint store."""

    def __init__(self, args, cfg, state, store, device, dtype, layout_fn):
        import torch

        from network import ChessNet
        from replay import Replay

        self.cfg = cfg
        self.store = store
        self.device = device
        self.dtype = dtype
        torch.manual_seed(cfg["seed"])
        self.rng = np.random.default_rng(cfg["seed"])
        net = ChessNet(cfg["width"], cfg["blocks"])
        if device.type == "xla":
            net = net.to(device)
        else:
            net = net.to(device, memory_format=torch.channels_last)
        if state:
            net.load_state_dict(state["model"])
        self.net = net
        n, games, cap, micro = layout_fn(args, cfg, net, device, dtype)
        self.actors = n
        self.games_per_actor = games
        self.inference_cap = cap
        self.micro = micro
        self.opt = torch.optim.SGD(
            net.parameters(), lr=cfg["lr"], momentum=0.9, nesterov=True, weight_decay=1e-4
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
        self.step = self.credit = self.completed = self.capped = 0
        self.replay = Replay(cfg["capacity"])
        if state:
            self.opt.load_state_dict(state["optimizer"])
            if self.scaler.is_enabled() and state["scaler"]:
                self.scaler.load_state_dict(state["scaler"])
            self.step, self.credit, self.completed, self.capped = (
                state[k] for k in ("step", "credit", "games", "capped")
            )
            self.rng.bit_generator.state = state["numpy_rng"]
            torch.set_rng_state(state["torch_rng"])
            if device.type == "cuda" and state.get("cuda_rng") is not None:
                torch.cuda.set_rng_state(state["cuda_rng"], device)
            self.replay.restore(store.refs, store.shards, state["rows"])
        self.last_save = None

    @property
    def total_rows(self):
        return self.replay.total

    @property
    def replay_len(self):
        return len(self.replay)

    @property
    def can_train(self):
        return len(self.replay) >= self.cfg["warm_rows"] and self.credit >= self.cfg["batch"]

    def ingest(self, finished):
        for x, ids, visits, z, was_capped in finished:
            self.replay.append(x, ids, visits, z)
            self.credit += self.cfg["reuse"] * len(x)
            self.completed += 1
            self.capped += int(was_capped)

    def train_step(self):
        loss, advanced = update(
            self.net,
            self.opt,
            self.scaler,
            self.replay,
            self.rng,
            self.cfg,
            self.micro,
            self.device,
            self.dtype,
            self.step,
        )
        should_publish = False
        if advanced:
            self.step += 1
            self.credit -= self.cfg["batch"]
            should_publish = self.step % 8 == 0
        if not math.isfinite(loss):
            raise FloatingPointError("nonfinite training loss")
        return loss, advanced, should_publish

    def poll(self, wait=False):
        return self.store.poll(wait=wait)

    def maybe_save(self, now, checkpoint_minutes):
        if self.last_save is None:
            self.last_save = now
        if now - self.last_save >= checkpoint_minutes * 60 and self.store.job is None:
            self.save()
            self.last_save = now
            return True
        return False

    def save(self):
        import torch

        snap = {
            "format": 1,
            "config": self.cfg,
            "model": self.net.state_dict(),
            "optimizer": self.opt.state_dict(),
            "scaler": self.scaler.state_dict(),
            "step": self.step,
            "rows": self.replay.total,
            "games": self.completed,
            "capped": self.capped,
            "credit": self.credit,
            "numpy_rng": self.rng.bit_generator.state,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": (
                torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None
            ),
        }
        return self.store.submit(snap, self.replay)

    def close(self):
        self.store.close()


class BenchmarkLearner(BaseLearner):
    """Zero-PyTorch game sink for CPU self-play benchmarking."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.completed = 0
        self.capped = 0
        self.total_rows = 0
        self.finished_bytes = 0

    def ingest(self, finished):
        for x, ids, visits, z, was_capped in finished:
            self.total_rows += len(x)
            self.completed += 1
            self.capped += int(was_capped)
            self.finished_bytes += x.nbytes + ids.nbytes + visits.nbytes + z.nbytes
