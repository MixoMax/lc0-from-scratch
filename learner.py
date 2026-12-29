"""Replay ingestion, optimizer updates, and checkpoint persistence."""

import copy
import math

import numpy as np

from status import status_phase


def _scheduled_lr(cfg, step):
    fraction = min(1.0, max(0, step - 100) / cfg["decay_steps"])
    return cfg["lr"] * min(1.0, (step + 1) / 100) * (0.1 + 0.45 * (1 + math.cos(math.pi * fraction)))


def update(model, optimizer, scaler, replay, rng, cfg, micro, device, dtype, step):
    import torch

    from hardware import amp
    from network import legal_logits

    batch = cfg["batch"]
    lr = _scheduled_lr(cfg, step)
    for group in optimizer.param_groups:
        group["lr"] = lr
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
        return loss_value, True
    return loss_sum.item(), scaler.get_scale() >= old


def update_v2(model, optimizer, scaler, replay, rng, cfg, micro, device, dtype, step):
    import torch
    import torch.nn.functional as F

    from encoding import N_ACTIONS
    from hardware import amp
    from network import legal_logits

    batch = cfg["batch"]
    lr = _scheduled_lr(cfg, step)
    for group in optimizer.param_groups:
        group["lr"] = lr
    q_weight = float(cfg.get("q_weight", 0.3))
    tpu = device.type == "xla"
    states, actions, counts, outcomes, q_roots, moves_left, flags = replay.sample_v2(
        rng, batch, full_width=tpu
    )
    optimizer.zero_grad(set_to_none=True)
    loss_sum = torch.zeros((), device=device)
    packed, legal, visits, result, q_t, mlh_t, flags_t = (
        torch.as_tensor(a, device=device, dtype=dt)
        for a, dt in (
            (states, torch.uint8),
            (actions, torch.long),
            (counts, torch.float32),
            (outcomes, torch.float32),
            (q_roots, torch.float32),
            (moves_left, torch.float32),
            (flags, torch.int32),
        )
    )
    scale_micro = micro / batch
    for start in range(0, batch, micro):
        take = slice(start, start + micro)
        x = packed[take]
        ids = legal[take]
        n = torch.where(ids == N_ACTIONS, torch.zeros_like(visits[take]), visits[take].clamp_min(0.0))
        z = result[take]
        q = q_t[take].clamp(-1.0, 1.0)
        mlh_target = mlh_t[take] / 100.0
        fl = flags_t[take]
        pol_mask = (fl & 1).float()
        mlh_mask = ((fl & 2) > 0).float()
        pol_denom = pol_mask.sum().clamp_min(1.0)
        mlh_denom = mlh_mask.sum().clamp_min(1.0)
        with amp(device, dtype):
            p, v, sp, mlh_pred = model(x, return_aux=True)
            pi = n / n.sum(1, keepdim=True).clamp_min(1e-8)
            pol = (-(pi * legal_logits(p, ids).log_softmax(1)).sum(1) * pol_mask).sum() / pol_denom

            pi_pow = torch.where(pi > 0.0, pi.clamp_min(1e-12).pow(0.25), torch.zeros_like(pi))
            pi_soft = pi_pow / pi_pow.sum(1, keepdim=True).clamp_min(1e-8)
            soft_pol = (-(pi_soft * legal_logits(sp, ids).log_softmax(1)).sum(1) * pol_mask).sum() / pol_denom

            u = (1.0 - q.abs()) / 3.0
            q_wdl = torch.stack((q.clamp_min(0.0) + u, u, (-q).clamp_min(0.0) + u), dim=1)
            target_wdl = (1.0 - q_weight) * z + q_weight * q_wdl
            val = -(target_wdl * v.float().log_softmax(1)).sum(1).mean()

            huber = F.huber_loss(
                mlh_pred.float().reshape(-1), mlh_target, delta=0.5, reduction="none"
            )
            mlh_loss = (huber * mlh_mask).sum() / mlh_denom
            loss = (pol + 0.25 * soft_pol + val + 0.05 * mlh_loss) * scale_micro
        scaler.scale(loss).backward()
        loss_sum += loss.detach()
    scaler.unscale_(optimizer)
    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=not tpu and not scaler.is_enabled()
    )
    if tpu:
        import torch_xla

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
        return loss_value, True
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

        from network import build_model
        from replay import Replay

        self.cfg = cfg
        self.arch = cfg.get("arch", "v1")
        self.store = store
        self.device = device
        self.dtype = dtype
        torch.manual_seed(cfg["seed"])
        self.rng = np.random.default_rng(cfg["seed"])
        self.ema_decay = float(cfg.get("ema_decay", 0.995 if self.arch == "v2" else 0.0))
        with status_phase(
            "model", f"building and initializing {self.arch} model on {device}"
        ) as ph:
            net = build_model(cfg)
            if device.type == "xla":
                net = net.to(device)
            else:
                net = net.to(device, memory_format=torch.channels_last)
            if state:
                if state.get("format") == 2:
                    net.load_state_dict(state.get("train_model", state["model"]))
                else:
                    net.load_state_dict(state["model"])
            self.net = net

            if self.arch == "v2" and self.ema_decay > 0.0:
                ema_net = copy.deepcopy(net).eval().requires_grad_(False)
                if state and state.get("format") == 2:
                    ema_net.load_state_dict(state["model"])
                self.ema_net = ema_net
            else:
                self.ema_net = None
            ph.done_detail = f"{sum(p.numel() for p in net.parameters()):,} params"

        n, games, cap, micro = layout_fn(args, cfg, net, device, dtype)
        self.actors = n
        self.games_per_actor = games
        self.inference_cap = cap
        self.micro = micro

        if self.arch == "v2":
            decay_params = [p for p in net.parameters() if p.requires_grad and p.ndim >= 2]
            nodecay_params = [p for p in net.parameters() if p.requires_grad and p.ndim < 2]
            self.opt = torch.optim.AdamW(
                [
                    {"params": decay_params, "weight_decay": float(cfg.get("weight_decay", 1e-4))},
                    {"params": nodecay_params, "weight_decay": 0.0},
                ],
                lr=cfg["lr"],
                betas=(0.9, 0.999),
                eps=1e-8,
            )
        else:
            self.opt = torch.optim.SGD(
                net.parameters(), lr=cfg["lr"], momentum=0.9, nesterov=True, weight_decay=1e-4
            )
        self.scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
        self.step = self.credit = self.completed = self.capped = 0
        with status_phase("replay", f"allocating replay buffer (capacity={cfg['capacity']:,})"):
            self.replay = Replay(cfg["capacity"])
        if state:
            with status_phase("checkpoint", "restoring optimizer and RNG state") as ph:
                self.opt.load_state_dict(state["optimizer"])
                if self.scaler.is_enabled() and state.get("scaler"):
                    self.scaler.load_state_dict(state["scaler"])
                self.step, self.credit, self.completed, self.capped = (
                    state[k] for k in ("step", "credit", "games", "capped")
                )
                self.rng.bit_generator.state = state["numpy_rng"]
                torch.set_rng_state(state["torch_rng"])
                if device.type == "cuda" and state.get("cuda_rng") is not None:
                    torch.cuda.set_rng_state(state["cuda_rng"], device)
                ph.done_detail = f"step={self.step}"
            self.replay.restore(store.refs, store.shards, state["rows"])
        self.last_save = None

    @property
    def eval_net(self):
        return self.ema_net if self.ema_net is not None else self.net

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
        from replay import unpack_finished

        for item in finished:
            x, ids, visits, z, was_capped, q_root, moves_left, flags = unpack_finished(item)
            self.replay.append(x, ids, visits, z, q_root=q_root, moves_left=moves_left, flags=flags)
            self.credit += self.cfg["reuse"] * len(x)
            self.completed += 1
            self.capped += int(was_capped)

    def _update_ema(self):
        import torch

        if self.ema_net is None:
            return
        decay = min(self.ema_decay, (1.0 + self.step) / (10.0 + self.step))
        alpha = 1.0 - decay
        with torch.no_grad():
            for ep, p in zip(self.ema_net.parameters(), self.net.parameters()):
                ep.lerp_(p.detach(), alpha)
            for eb, b in zip(self.ema_net.buffers(), self.net.buffers()):
                eb.copy_(b)

    def train_step(self):
        fn = update_v2 if self.arch == "v2" else update
        loss, advanced = fn(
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
            if self.arch == "v2":
                self._update_ema()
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

        if self.arch == "v2":
            snap = {
                "format": 2,
                "config": self.cfg,
                "model": self.eval_net.state_dict(),
                "train_model": self.net.state_dict(),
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
        else:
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
        from replay import unpack_finished

        for item in finished:
            x, ids, visits, z, was_capped, q_root, moves_left, flags = unpack_finished(item)
            self.total_rows += len(x)
            self.completed += 1
            self.capped += int(was_capped)
            self.finished_bytes += (
                x.nbytes
                + ids.nbytes
                + visits.nbytes
                + z.nbytes
                + q_root.nbytes
                + moves_left.nbytes
                + flags.nbytes
            )
