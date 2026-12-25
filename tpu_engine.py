"""Pure-JAX TPU v5e-1 / v6e-1 training and inference engine (zero Flax/Optax).

All ``jax`` imports are deferred inside functions so modules importing helpers
from this file remain importable on CPU-only/PyTorch machines.
"""

import functools
import json
import math
import os
import queue
import threading
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np

from encoding import MAX_LEGAL, N_ACTIONS
from network_jax import (
    count_params,
    estimate_flops_per_pos,
    forward_v2,
    fwd_flops_per_pos,
    init_v2_params,
    jax_params_to_torch_state_dict,
    torch_state_dict_to_jax_params,
    unpack_packed_to_nhwc_np,
)


class TrainState(NamedTuple):
    params: dict
    ema_params: dict
    m: dict
    v: dict
    step: object


def _detect_profile(device):
    kind = str(getattr(device, "device_kind", "unknown"))
    platform = str(getattr(device, "platform", "unknown")).lower()
    low = kind.lower()
    if platform == "cpu":
        return {
            "tier": "cpu",
            "peak_tflops": 1.0,
            "hbm_gib": 16.0,
            "mxu": 1,
            "device_kind": kind,
        }
    if "v6" in low or "trillium" in low:
        return {
            "tier": "v6e",
            "peak_tflops": 918.0,
            "hbm_gib": 32.0,
            "mxu": 256,
            "device_kind": kind,
        }
    if "v5e" in low or "v5 lite" in low:
        return {
            "tier": "v5e",
            "peak_tflops": 197.0,
            "hbm_gib": 16.0,
            "mxu": 128,
            "device_kind": kind,
        }
    return {
        "tier": "tpu_unknown",
        "peak_tflops": 197.0,
        "hbm_gib": 16.0,
        "mxu": 128,
        "device_kind": kind,
    }


def configure_tpu_jax(workdir=None, dtype_name="auto", device_name="auto"):
    """Configure persistent XLA cache, select TPU device, and determine compute dtype."""
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    import jax
    import jax.numpy as jnp

    from hardware import tpu_in_use_error

    if workdir is not None:
        cache_dir = Path(workdir) / "xla_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        jax.config.update("jax_compilation_cache_dir", str(cache_dir))
        for key, val in (
            ("jax_persistent_cache_min_entry_size_bytes", -1),
            ("jax_persistent_cache_min_compile_time_secs", 0),
        ):
            try:
                jax.config.update(key, val)
            except Exception:
                pass

    try:
        device = jax.devices("cpu")[0] if device_name == "cpu" else jax.devices()[0]
    except Exception as exc:
        err = tpu_in_use_error(exc)
        if err is not None:
            raise err from exc
        raise
    profile = _detect_profile(device)
    if dtype_name == "fp32":
        compute_dtype = jnp.float32
    elif dtype_name == "bf16":
        compute_dtype = jnp.bfloat16
    elif dtype_name == "auto":
        compute_dtype = jnp.float32 if profile["tier"] == "cpu" else jnp.bfloat16
    else:
        raise ValueError(f"TPU JAX backend supports dtype auto/bf16/fp32, got {dtype_name!r}")
    return device, compute_dtype, profile


def legal_logits_jax(policy, ids):
    """Mask illegal/padding actions to -1e9 in FP32."""
    import jax.numpy as jnp

    clamped = jnp.minimum(ids, N_ACTIONS - 1)
    gathered = jnp.take_along_axis(policy.astype(jnp.float32), clamped, axis=1)
    return jnp.where(ids == N_ACTIONS, -1e9, gathered)


def loss_fn(params, batch, cfg, compute_dtype):
    """Combined ChessNetV2 training loss in FP32.

    Standardized auxiliary targets/weights:
      - soft-policy T=4 CE: weight ``cfg.get("soft_policy_weight", 0.25)``
      - Q-mixed WDL CE: blend weight ``cfg.get("q_weight", 0.3)``
      - MLH Huber: target = ``moves_left / 100.0``, ``delta = 0.5``,
        weight ``cfg.get("mlh_weight", 0.05)``
    """
    import jax
    import jax.numpy as jnp

    policy, wdl_logits, soft_policy, mlh = forward_v2(
        params, batch["states"], compute_dtype=compute_dtype, return_aux=True
    )

    actions = batch["actions"].astype(jnp.int32)
    flags = batch["flags"].astype(jnp.uint32)
    policy_mask = (flags & 1).astype(jnp.float32)
    mlh_mask = ((flags & 2) > 0).astype(jnp.float32)
    pol_denom = jnp.maximum(jnp.sum(policy_mask), 1.0)
    mlh_denom = jnp.maximum(jnp.sum(mlh_mask), 1.0)

    visits = jnp.where(actions == N_ACTIONS, 0.0, jnp.maximum(batch["visits"].astype(jnp.float32), 0.0))
    pi = visits / jnp.maximum(jnp.sum(visits, axis=1, keepdims=True), 1e-8)

    log_p = jax.nn.log_softmax(legal_logits_jax(policy, actions), axis=1)
    pol_loss = jnp.sum(-jnp.sum(pi * log_p, axis=1) * policy_mask) / pol_denom

    # Safe power avoids NaN gradient at pi == 0.
    pi_pow = jnp.where(pi > 0.0, jnp.power(jnp.maximum(pi, 1e-12), 0.25), 0.0)
    pi_soft = pi_pow / jnp.maximum(jnp.sum(pi_pow, axis=1, keepdims=True), 1e-8)
    log_ps = jax.nn.log_softmax(legal_logits_jax(soft_policy, actions), axis=1)
    soft_pol_loss = jnp.sum(-jnp.sum(pi_soft * log_ps, axis=1) * policy_mask) / pol_denom

    q = jnp.clip(batch["q_root"].astype(jnp.float32), -1.0, 1.0)
    u = (1.0 - jnp.abs(q)) / 3.0
    q_wdl = jnp.stack((jnp.maximum(q, 0.0) + u, u, jnp.maximum(-q, 0.0) + u), axis=1)
    q_weight = float(cfg.get("q_weight", 0.3))
    z_target = (1.0 - q_weight) * batch["wdl"].astype(jnp.float32) + q_weight * q_wdl
    log_v = jax.nn.log_softmax(wdl_logits.astype(jnp.float32), axis=1)
    val_loss = -jnp.mean(jnp.sum(z_target * log_v, axis=1))

    # Standardized MLH target = moves_left / 100.0, Huber delta = 0.5, weight = 0.05.
    target_mlh = batch["moves_left"].astype(jnp.float32) / 100.0
    diff = jnp.abs(mlh.astype(jnp.float32) - target_mlh)
    delta = float(cfg.get("mlh_delta", 0.5))
    huber = jnp.where(diff <= delta, 0.5 * diff * diff, delta * (diff - 0.5 * delta))
    mlh_loss = jnp.sum(huber * mlh_mask) / mlh_denom

    soft_w = float(cfg.get("soft_policy_weight", 0.25))
    mlh_w = float(cfg.get("mlh_weight", 0.05))
    total = pol_loss + soft_w * soft_pol_loss + val_loss + mlh_w * mlh_loss
    return total, (pol_loss, soft_pol_loss, val_loss, mlh_loss)


def make_train_k_steps_fn(cfg, compute_dtype, k_steps):
    """Build a JIT-compiled k-step loop with buffer donation, AdamW, EMA, and finite guard."""
    import jax
    import jax.numpy as jnp
    from jax import lax, tree_util

    base_lr = float(cfg["lr"])
    decay_steps = float(max(1, cfg["decay_steps"]))
    weight_decay = float(cfg.get("weight_decay", 1e-4))
    ema_decay = float(cfg.get("ema_decay", 0.995))
    b1 = 0.9
    b2 = 0.999
    eps = 1e-8
    clip_norm = 1.0
    k_steps = int(k_steps)

    val_and_grad = jax.value_and_grad(
        lambda p, b: loss_fn(p, b, cfg, compute_dtype), has_aux=True
    )

    @functools.partial(jax.jit, donate_argnums=(0,))
    def train_k_steps(state, super_batch):
        zero = jnp.zeros((), dtype=jnp.float32)
        init_metrics = {
            "loss": zero,
            "pol_loss": zero,
            "soft_pol_loss": zero,
            "val_loss": zero,
            "mlh_loss": zero,
            "grad_norm": zero,
            "lr": zero,
            "skipped": zero,
        }

        def body_fn(i, carry):
            st, acc = carry
            mb = tree_util.tree_map(lambda a: a[i], super_batch)
            (loss, (pol_loss, soft_pol_loss, val_loss, mlh_loss)), grads = val_and_grad(
                st.params, mb
            )
            grads = tree_util.tree_map(lambda g: g.astype(jnp.float32), grads)
            sq_sum = sum(jnp.sum(jnp.square(g)) for g in tree_util.tree_leaves(grads))
            gn = jnp.sqrt(sq_sum)

            s_f = st.step.astype(jnp.float32)
            frac = jnp.clip((s_f - 100.0) / decay_steps, 0.0, 1.0)
            warmup = jnp.minimum(1.0, (s_f + 1.0) / 100.0)
            lr = base_lr * warmup * (0.1 + 0.45 * (1.0 + jnp.cos(jnp.pi * frac)))

            is_finite = jnp.isfinite(loss) & jnp.isfinite(gn)

            def apply_update(operand):
                cur, g_tree, gnorm, cur_lr = operand
                scale = jnp.minimum(1.0, clip_norm / jnp.maximum(gnorm, 1e-12))
                g_clip = tree_util.tree_map(lambda g: g * scale, g_tree)
                next_step = cur.step + 1
                next_sf = next_step.astype(jnp.float32)
                bc1 = 1.0 - jnp.power(b1, next_sf)
                bc2 = 1.0 - jnp.power(b2, next_sf)

                m_new = tree_util.tree_map(lambda m, g: b1 * m + (1.0 - b1) * g, cur.m, g_clip)
                v_new = tree_util.tree_map(
                    lambda v, g: b2 * v + (1.0 - b2) * (g * g), cur.v, g_clip
                )

                def step_param(p, m, v):
                    upd = (m / bc1) / (jnp.sqrt(v / bc2) + eps)
                    if p.ndim >= 2:
                        return p - cur_lr * (upd + weight_decay * p)
                    return p - cur_lr * upd

                p_new = tree_util.tree_map(step_param, cur.params, m_new, v_new)
                if ema_decay > 0.0:
                    d = jnp.minimum(ema_decay, (1.0 + cur.step.astype(jnp.float32)) / (10.0 + cur.step.astype(jnp.float32)))
                    ema_new = tree_util.tree_map(
                        lambda e, p: d * e + (1.0 - d) * p, cur.ema_params, p_new
                    )
                else:
                    ema_new = p_new
                return TrainState(p_new, ema_new, m_new, v_new, next_step), zero

            def skip_update(operand):
                cur, _, _, _ = operand
                return cur, jnp.ones((), dtype=jnp.float32)

            new_st, was_skipped = lax.cond(
                is_finite, apply_update, skip_update, (st, grads, gn, lr)
            )
            new_acc = {
                "loss": acc["loss"] + jnp.where(is_finite, loss, zero),
                "pol_loss": acc["pol_loss"] + jnp.where(is_finite, pol_loss, zero),
                "soft_pol_loss": acc["soft_pol_loss"] + jnp.where(is_finite, soft_pol_loss, zero),
                "val_loss": acc["val_loss"] + jnp.where(is_finite, val_loss, zero),
                "mlh_loss": acc["mlh_loss"] + jnp.where(is_finite, mlh_loss, zero),
                "grad_norm": acc["grad_norm"] + jnp.where(is_finite, gn, zero),
                "lr": lr,
                "skipped": acc["skipped"] + was_skipped,
            }
            return new_st, new_acc

        final_state, total_metrics = lax.fori_loop(0, k_steps, body_fn, (state, init_metrics))
        valid_count = jnp.maximum(jnp.float32(k_steps) - total_metrics["skipped"], 1.0)
        mean_metrics = {
            "loss": total_metrics["loss"] / valid_count,
            "pol_loss": total_metrics["pol_loss"] / valid_count,
            "soft_pol_loss": total_metrics["soft_pol_loss"] / valid_count,
            "val_loss": total_metrics["val_loss"] / valid_count,
            "mlh_loss": total_metrics["mlh_loss"] / valid_count,
            "grad_norm": total_metrics["grad_norm"] / valid_count,
            "lr": total_metrics["lr"],
            "skipped": total_metrics["skipped"],
        }
        return final_state, mean_metrics

    return train_k_steps


class JAXTrainer:
    """Pure-JAX TPU trainer managing replay, TrainState, k-step updates, and format-2 checkpoints."""

    def __init__(self, cfg, state, store, device, compute_dtype, profile):
        import jax
        import jax.numpy as jnp
        from jax import tree_util

        from replay import Replay

        self.cfg = dict(cfg)
        self.store = store
        self.device = device
        self.compute_dtype = compute_dtype
        self.profile = profile
        self.k_steps = int(self.cfg.get("k_steps", 8))
        self.rng = np.random.default_rng(self.cfg["seed"])
        self.replay = Replay(self.cfg["capacity"])
        self.step = 0
        self.credit = 0
        self.completed = 0
        self.capped = 0
        self.last_save = None
        self._jax = jax
        self._jnp = jnp
        self._tree_util = tree_util

        params_np = init_v2_params(
            width=self.cfg["width"],
            blocks=self.cfg["blocks"],
            key_size=self.cfg.get("key_size"),
            se_channels=self.cfg.get("se_channels"),
            seed=self.cfg["seed"],
        )
        ema_np = tree_util.tree_map(lambda a: a.copy(), params_np)
        m_np = tree_util.tree_map(lambda a: np.zeros_like(a, dtype=np.float32), params_np)
        v_np = tree_util.tree_map(lambda a: np.zeros_like(a, dtype=np.float32), params_np)
        self.param_count = count_params(params_np)

        self.state = TrainState(
            params=jax.device_put(params_np, device),
            ema_params=jax.device_put(ema_np, device),
            m=jax.device_put(m_np, device),
            v=jax.device_put(v_np, device),
            step=jax.device_put(jnp.array(0, dtype=jnp.int32), device),
        )
        if state is not None:
            self.load_snapshot(state)
        self._train_fn = make_train_k_steps_fn(self.cfg, compute_dtype, self.k_steps)

    @property
    def params(self):
        return self.state.params

    @property
    def ema_params(self):
        return self.state.ema_params

    @property
    def total_rows(self):
        return self.replay.total

    @property
    def replay_len(self):
        return len(self.replay)

    @property
    def can_train(self):
        return (
            len(self.replay) >= self.cfg["warm_rows"]
            and self.credit >= self.k_steps * self.cfg["batch"]
        )

    def ingest(self, finished):
        from replay import unpack_finished

        reuse = self.cfg["reuse"]
        for item in finished:
            x, ids, visits, z, was_capped, q_root, moves_left, flags = unpack_finished(item)
            self.replay.append(x, ids, visits, z, q_root=q_root, moves_left=moves_left, flags=flags)
            self.credit += reuse * len(x)
            self.completed += 1
            self.capped += int(was_capped)

    def train_k_steps(self, super_batch):
        sb_dev = self._tree_util.tree_map(
            lambda a: self._jax.device_put(np.ascontiguousarray(a), self.device), super_batch
        )
        self.state, metrics_dev = self._train_fn(self.state, sb_dev)
        metrics_np = self._jax.device_get(metrics_dev)
        metrics = {k: float(v) for k, v in metrics_np.items()}
        skipped = int(round(metrics["skipped"]))
        advanced = max(0, self.k_steps - skipped)
        self.step = int(self._jax.device_get(self.state.step))
        self.credit -= advanced * self.cfg["batch"]
        metrics["advanced"] = advanced
        return metrics

    def snapshot_state(self):
        params_np = self._jax.device_get(self.state.params)
        ema_np = self._jax.device_get(self.state.ema_params)
        m_np = self._jax.device_get(self.state.m)
        v_np = self._jax.device_get(self.state.v)
        step_val = int(self._jax.device_get(self.state.step))
        return {
            "format": 2,
            "config": dict(self.cfg),
            "model": jax_params_to_torch_state_dict(ema_np),
            "train_model": jax_params_to_torch_state_dict(params_np),
            "opt_m": jax_params_to_torch_state_dict(m_np),
            "opt_v": jax_params_to_torch_state_dict(v_np),
            "step": step_val,
            "rows": self.replay.total,
            "games": self.completed,
            "capped": self.capped,
            "credit": self.credit,
            "numpy_rng": self.rng.bit_generator.state,
        }

    def load_snapshot(self, state):
        if state.get("format") != 2:
            raise ValueError(f"JAXTrainer expects checkpoint format 2, got {state.get('format')}")
        ema_np = torch_state_dict_to_jax_params(state["model"])
        params_np = (
            torch_state_dict_to_jax_params(state["train_model"])
            if "train_model" in state
            else self._tree_util.tree_map(lambda a: a.copy(), ema_np)
        )
        m_np = (
            torch_state_dict_to_jax_params(state["opt_m"])
            if "opt_m" in state
            else self._tree_util.tree_map(lambda a: np.zeros_like(a, dtype=np.float32), params_np)
        )
        v_np = (
            torch_state_dict_to_jax_params(state["opt_v"])
            if "opt_v" in state
            else self._tree_util.tree_map(lambda a: np.zeros_like(a, dtype=np.float32), params_np)
        )
        step_val = int(state["step"])
        self.state = TrainState(
            params=self._jax.device_put(params_np, self.device),
            ema_params=self._jax.device_put(ema_np, self.device),
            m=self._jax.device_put(m_np, self.device),
            v=self._jax.device_put(v_np, self.device),
            step=self._jax.device_put(self._jnp.array(step_val, dtype=self._jnp.int32), self.device),
        )
        self.step = step_val
        self.credit = int(state["credit"])
        self.completed = int(state["games"])
        self.capped = int(state["capped"])
        if "numpy_rng" in state and state["numpy_rng"] is not None:
            self.rng.bit_generator.state = state["numpy_rng"]
        if self.store is not None:
            self.replay.restore(self.store.refs, self.store.shards, state["rows"])

    def poll(self, wait=False):
        return self.store.poll(wait=wait) if self.store is not None else True

    def maybe_save(self, now, checkpoint_minutes):
        if self.store is None:
            return False
        if self.last_save is None:
            self.last_save = now
        if now - self.last_save >= checkpoint_minutes * 60 and self.store.job is None:
            self.save()
            self.last_save = now
            return True
        return False

    def save(self):
        if self.store is None:
            return False
        return self.store.submit(self.snapshot_state(), self.replay)

    def close(self):
        if self.store is not None:
            self.store.close()


class JAXEvaluator:
    """Async ping-pong fixed-shape JIT leaf evaluator for TPU v5e-1 / v6e-1."""

    def __init__(self, params, compute_dtype, cap):
        import jax
        import jax.numpy as jnp
        from jax import tree_util

        self._tree_util = tree_util
        self._jnp = jnp
        self.params = tree_util.tree_map(lambda a: jnp.array(a, copy=True), params)
        self.compute_dtype = compute_dtype
        self.cap = int(cap)
        self._s = np.empty((self.cap, 8, 8, 64), dtype=np.int8)
        self._a = np.full((self.cap, MAX_LEGAL), N_ACTIONS, dtype=np.int32)
        self.total_legal = 0

        @jax.jit
        def infer_fn(p, states_nhwc_int8, legal_ids):
            policy, wdl_logits = forward_v2(
                p, states_nhwc_int8, compute_dtype=compute_dtype, return_aux=False
            )
            probs = jax.nn.softmax(legal_logits_jax(policy, legal_ids), axis=1)
            wdl = jax.nn.softmax(wdl_logits.astype(jnp.float32), axis=1)
            value = (wdl[:, 0] - wdl[:, 2])[:, None]
            return jnp.concatenate((probs, value), axis=1)

        self._infer_fn = infer_fn

    def _prepare_chunk(self, states_nhwc, legal_ids):
        n = states_nhwc.shape[0]
        width = legal_ids.shape[1]
        if states_nhwc.ndim == 2:
            states_nhwc = unpack_packed_to_nhwc_np(states_nhwc)
        if n == self.cap and width == MAX_LEGAL and states_nhwc.dtype == np.int8:
            s_in = np.ascontiguousarray(states_nhwc)
            a_in = np.ascontiguousarray(legal_ids, dtype=np.int32)
        else:
            self._s[:n] = states_nhwc
            if n < self.cap:
                self._s[n:] = self._s[n - 1]
            self._a[:n, :width] = legal_ids
            if width < MAX_LEGAL:
                self._a[:n, width:] = N_ACTIONS
            if n < self.cap:
                self._a[n:] = self._a[n - 1]
            s_in = self._s.copy()
            a_in = self._a.copy()
        return s_in, a_in, width

    def submit(self, slot_idx, states_nhwc, legal_ids):
        """Dispatch a slot's leaf batch asynchronously onto the TPU without blocking."""
        n = states_nhwc.shape[0]
        futures = []
        for base in range(0, n, self.cap):
            end = min(n, base + self.cap)
            s_in, a_in, width = self._prepare_chunk(states_nhwc[base:end], legal_ids[base:end])
            fut = self._infer_fn(self.params, s_in, a_in)
            futures.append((base, end, width, fut))
        return (slot_idx, futures)

    def finish(self, pending, actors):
        """Block for a submitted TPU future, write results into actor shm, and notify slot."""
        slot_idx, futures = pending
        target = actors.views[slot_idx][2]
        for base, end, width, fut in futures:
            out = np.asarray(fut)
            count = end - base
            target[base:end, :width] = out[:count, :width]
            target[base:end, -1] = out[:count, MAX_LEGAL]
        if hasattr(actors, "notify_slot"):
            actors.notify_slot(slot_idx)
        else:
            actors.events[slot_idx].set()

    def serve(self, actors, messages):
        """Synchronous gather/scatter fallback (e.g. for tune_search)."""
        rows_per_slot = actors.views[messages[0][0]][0].shape[0]
        width = max(m[1] for m in messages)
        total = len(messages) * rows_per_slot
        batches = 0
        for base in range(0, total, self.cap):
            count = min(self.cap, total - base)
            spans = []
            at = 0
            while at < count:
                slot, start = divmod(base + at, rows_per_slot)
                idx = messages[slot][0]
                n = min(count - at, rows_per_slot - start)
                src = slice(start, start + n)
                dst = slice(at, at + n)
                xs, ids, _ = actors.views[idx]
                if xs.ndim == 2:
                    self._s[dst] = unpack_packed_to_nhwc_np(xs[src])
                else:
                    self._s[dst] = xs[src]
                self._a[dst, :width] = ids[src, :width]
                if width < MAX_LEGAL:
                    self._a[dst, width:] = N_ACTIONS
                spans.append((idx, src, dst))
                at += n
            if count < self.cap:
                self._s[count:] = self._s[count - 1]
                self._a[count:] = self._a[count - 1]
            out = np.asarray(self._infer_fn(self.params, self._s, self._a))
            for idx, src, dst in spans:
                target = actors.views[idx][2]
                target[src, :width] = out[dst, :width]
                target[src, -1] = out[dst, MAX_LEGAL]
                if src.stop == rows_per_slot:
                    if hasattr(actors, "notify_slot"):
                        actors.notify_slot(idx)
                    else:
                        actors.events[idx].set()
            batches += 1
        return batches

    def sync_weights(self, ema_params):
        # Copy so subsequent donated train_k_steps calls cannot invalidate evaluator buffers.
        self.params = self._tree_util.tree_map(lambda a: self._jnp.array(a, copy=True), ema_params)

    def reset_stats(self):
        self.total_legal = 0

    def close(self):
        pass


class BatchPrefetcher:
    """Background daemon thread sampling & unpacking k*batch rows ahead of the TPU."""

    def __init__(self, replay, rng, batch_size, k_steps, unpack_fn=None, lock=None, min_rows=None):
        self.replay = replay
        self.rng = rng
        self.batch_size = int(batch_size)
        self.k_steps = int(k_steps)
        self.unpack_fn = unpack_fn or unpack_packed_to_nhwc_np
        self.lock = lock
        self.min_rows = max(1, int(batch_size if min_rows is None else min_rows))
        self._q = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._thread = None
        self._error = None

    def _sample_once(self):
        total = self.k_steps * self.batch_size
        if self.lock is not None:
            with self.lock:
                states_p, actions, visits, wdl, q_root, moves_left, flags = self.replay.sample_v2(
                    self.rng, total, full_width=True
                )
        else:
            states_p, actions, visits, wdl, q_root, moves_left, flags = self.replay.sample_v2(
                self.rng, total, full_width=True
            )
        states = self.unpack_fn(states_p)
        k, b = self.k_steps, self.batch_size
        return {
            "states": np.ascontiguousarray(states.reshape(k, b, 8, 8, 64), dtype=np.int8),
            "actions": np.ascontiguousarray(actions.reshape(k, b, -1), dtype=np.int32),
            "visits": np.ascontiguousarray(visits.reshape(k, b, -1), dtype=np.float32),
            "wdl": np.ascontiguousarray(wdl.reshape(k, b, 3), dtype=np.float32),
            "q_root": np.ascontiguousarray(q_root.reshape(k, b), dtype=np.float32),
            "moves_left": np.ascontiguousarray(moves_left.reshape(k, b), dtype=np.float32),
            "flags": np.ascontiguousarray(flags.reshape(k, b), dtype=np.uint8),
        }

    def _run(self):
        try:
            while not self._stop.is_set():
                if len(self.replay) < self.min_rows:
                    self._stop.wait(0.05)
                    continue
                batch = self._sample_once()
                while not self._stop.is_set():
                    try:
                        self._q.put(batch, timeout=0.1)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:
            self._error = exc

    def start(self):
        if self._thread is None:
            self._stop.clear()
            self._error = None
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def get(self):
        if self._thread is None:
            self.start()
        while True:
            if self._error is not None:
                raise self._error
            try:
                return self._q.get(timeout=0.5)
            except queue.Empty:
                continue

    next = get

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    close = stop


def run_tpu_selftest(args, cfg):
    """Verify JAX/PyTorch parity, round-trip bridge, and benchmark infer & train MFU%."""
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    device, compute_dtype, profile = configure_tpu_jax(
        getattr(args, "workdir", None),
        getattr(args, "dtype", "auto"),
        getattr(args, "device", "auto"),
    )

    import jax
    import jax.numpy as jnp
    import torch

    from network import ChessNetV2
    width = cfg["width"]
    blocks = cfg["blocks"]
    key_size = cfg.get("key_size")
    se_channels = cfg.get("se_channels")
    infer_batch = int(getattr(args, "inference_batch", None) or 1024)
    train_batch = int(cfg["batch"])
    k_steps = int(cfg.get("k_steps", 8))

    print(
        f"tpu_selftest device={device} profile={json.dumps(profile)} dtype={compute_dtype} "
        f"width={width} blocks={blocks} infer_batch={infer_batch} batch={train_batch} k_steps={k_steps}",
        flush=True,
    )

    params_np = init_v2_params(width, blocks, key_size=key_size, se_channels=se_channels, seed=42)
    n_params = count_params(params_np)
    torch_sd = jax_params_to_torch_state_dict(params_np)
    torch_net = ChessNetV2(width, blocks, key_size=key_size, se_channels=se_channels).eval()
    torch_net.load_state_dict(torch_sd)
    rt_params = torch_state_dict_to_jax_params(torch_net.state_dict())

    rt_max_diff = max(
        float(np.max(np.abs(a - b)))
        for a, b in zip(jax.tree_util.tree_leaves(params_np), jax.tree_util.tree_leaves(rt_params))
    )

    # Parity check in FP32 on random packed positions.
    rng = np.random.default_rng(0)
    packed = rng.integers(0, 256, size=(8, 332), dtype=np.uint8)
    nhwc = unpack_packed_to_nhwc_np(packed)
    with torch.inference_mode():
        t_pol, t_wdl, t_soft, t_mlh = torch_net(torch.from_numpy(packed), return_aux=True)
    params_dev_fp32 = jax.device_put(params_np, device)
    j_pol, j_wdl, j_soft, j_mlh = forward_v2(
        params_dev_fp32, jax.device_put(nhwc, device), compute_dtype=jnp.float32, return_aux=True
    )
    parity = {
        "policy": float(np.max(np.abs(t_pol.numpy() - np.asarray(j_pol)))),
        "wdl": float(np.max(np.abs(t_wdl.numpy() - np.asarray(j_wdl)))),
        "soft_policy": float(np.max(np.abs(t_soft.numpy() - np.asarray(j_soft)))),
        "mlh": float(np.max(np.abs(t_mlh.numpy() - np.asarray(j_mlh)))),
        "bridge_roundtrip": rt_max_diff,
    }

    # Inference benchmark.
    params_dev = jax.device_put(params_np, device)
    ev = JAXEvaluator(params_dev, compute_dtype, infer_batch)
    s_inf = rng.integers(-1, 2, size=(infer_batch, 8, 8, 64), dtype=np.int8)
    a_inf = rng.integers(0, N_ACTIONS, size=(infer_batch, MAX_LEGAL), dtype=np.int32)
    t0 = time.perf_counter()
    np.asarray(ev._infer_fn(params_dev, s_inf, a_inf))
    infer_compile_s = time.perf_counter() - t0
    times = []
    for _ in range(10):
        t = time.perf_counter()
        np.asarray(ev._infer_fn(params_dev, s_inf, a_inf))
        times.append(time.perf_counter() - t)
    infer_ms = 1000.0 * float(np.median(times))
    infer_pos_s = infer_batch / (infer_ms / 1000.0)
    infer_tflops = infer_pos_s * fwd_flops_per_pos(width, blocks, key_size, se_channels) / 1e12
    infer_mfu = 100.0 * infer_tflops / max(profile["peak_tflops"], 1e-6)

    # Train k-steps benchmark.
    train_fn = make_train_k_steps_fn(cfg, compute_dtype, k_steps)
    m_np = jax.tree_util.tree_map(lambda a: np.zeros_like(a, dtype=np.float32), params_np)
    v_np = jax.tree_util.tree_map(lambda a: np.zeros_like(a, dtype=np.float32), params_np)
    st = TrainState(
        params=jax.device_put(params_np, device),
        ema_params=jax.device_put(params_np, device),
        m=jax.device_put(m_np, device),
        v=jax.device_put(v_np, device),
        step=jax.device_put(jnp.array(0, dtype=jnp.int32), device),
    )
    sb = {
        "states": jnp.zeros((k_steps, train_batch, 8, 8, 64), dtype=jnp.int8),
        "actions": jnp.tile(jnp.arange(MAX_LEGAL, dtype=jnp.int32), (k_steps, train_batch, 1)),
        "visits": jnp.ones((k_steps, train_batch, MAX_LEGAL), dtype=jnp.float32),
        "wdl": jnp.full((k_steps, train_batch, 3), 1.0 / 3.0, dtype=jnp.float32),
        "q_root": jnp.zeros((k_steps, train_batch), dtype=jnp.float32),
        "moves_left": jnp.full((k_steps, train_batch), 40.0, dtype=jnp.float32),
        "flags": jnp.full((k_steps, train_batch), 3, dtype=jnp.uint8),
    }
    t0 = time.perf_counter()
    st, met = train_fn(st, sb)
    jax.device_get(met)
    train_compile_s = time.perf_counter() - t0
    t_times = []
    for _ in range(3):
        t = time.perf_counter()
        st, met = train_fn(st, sb)
        jax.device_get(met)
        t_times.append(time.perf_counter() - t)
    train_ms = 1000.0 * float(np.median(t_times))
    train_pos_s = (k_steps * train_batch) / (train_ms / 1000.0)
    train_tflops = (
        train_pos_s * estimate_flops_per_pos(width, blocks, key_size, se_channels, train=True) / 1e12
    )
    train_mfu = 100.0 * train_tflops / max(profile["peak_tflops"], 1e-6)

    summary = {
        "tier": profile["tier"],
        "device_kind": profile["device_kind"],
        "params": n_params,
        "parity_max_abs_diff": parity,
        "infer_compile_s": round(infer_compile_s, 2),
        "infer_batch": infer_batch,
        "infer_ms": round(infer_ms, 2),
        "infer_pos_s": round(infer_pos_s, 1),
        "infer_tflops": round(infer_tflops, 1),
        "infer_mfu_pct": round(infer_mfu, 1),
        "train_compile_s": round(train_compile_s, 2),
        "train_batch": train_batch,
        "k_steps": k_steps,
        "train_k_ms": round(train_ms, 2),
        "train_pos_s": round(train_pos_s, 1),
        "train_tflops": round(train_tflops, 1),
        "train_mfu_pct": round(train_mfu, 1),
    }
    print(f"tpu_selftest_summary {json.dumps(summary)}", flush=True)
    return summary
