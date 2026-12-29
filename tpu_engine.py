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

from encoding import MAX_LEGAL, N_ACTIONS, STATE_BYTES
from network_jax import (
    INFER_MODES,
    count_params,
    estimate_flops_per_pos,
    forward_v2,
    forward_v2_infer,
    fwd_flops_per_pos,
    init_v2_params,
    jax_params_to_torch_state_dict,
    prepare_v2_infer_params,
    torch_state_dict_to_jax_params,
    unpack_packed_to_nhwc_np,
)
from status import format_duration, log_status, status_phase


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
    with status_phase(
        "jax", f"configuring JAX/TPU runtime (device={device_name}, dtype={dtype_name})"
    ) as ph:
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
        ph.done_detail = f"device={device}, tier={profile['tier']}, dtype={compute_dtype}"
    return device, compute_dtype, profile


def legal_logits_jax(policy, ids):
    """Mask illegal/padding actions to -1e9 in FP32."""
    import jax.numpy as jnp

    clamped = jnp.minimum(ids, N_ACTIONS - 1)
    gathered = jnp.take_along_axis(policy.astype(jnp.float32), clamped, axis=1)
    return jnp.where(ids == N_ACTIONS, -1e9, gathered)


def loss_fn(params, batch, cfg, compute_dtype, pol_denom=None, mlh_denom=None, val_scale=1.0):
    """Combined ChessNetV2 training loss in FP32.

    Standardized auxiliary targets/weights:
      - soft-policy T=4 CE: weight ``cfg.get("soft_policy_weight", 0.25)``
      - Q-mixed WDL CE: blend weight ``cfg.get("q_weight", 0.3)``
      - MLH Huber: target = ``moves_left / 100.0``, ``delta = 0.5``,
        weight ``cfg.get("mlh_weight", 0.05)``

    Optional ``pol_denom``, ``mlh_denom``, and ``val_scale`` support exact
    multi-microbatch gradient accumulation.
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
    if pol_denom is None:
        pol_denom = jnp.maximum(jnp.sum(policy_mask), 1.0)
    if mlh_denom is None:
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
    val_loss = -jnp.mean(jnp.sum(z_target * log_v, axis=1)) * val_scale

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


def make_train_k_steps_fn(cfg, compute_dtype, k_steps, donate_batch=True):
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

    batch_size = int(cfg["batch"])
    use_accum2 = batch_size >= 4096 and batch_size % 2 == 0
    half = batch_size // 2

    val_and_grad = jax.value_and_grad(
        lambda p, b, pd, md, vs: loss_fn(p, b, cfg, compute_dtype, pd, md, vs), has_aux=True
    )

    # Donate only state (arg 0); super_batch is read-only inside body_fn and XLA warns if donated.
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
            if use_accum2:
                # Exact 2-microbatch gradient accumulation halves peak HBM to avoid XLA auto-remat.
                flags_full = mb["flags"].astype(jnp.uint32)
                pol_d = jnp.maximum(jnp.sum((flags_full & 1).astype(jnp.float32)), 1.0)
                mlh_d = jnp.maximum(jnp.sum(((flags_full & 2) > 0).astype(jnp.float32)), 1.0)
                mb0 = tree_util.tree_map(lambda a: a[:half], mb)
                mb1 = tree_util.tree_map(lambda a: a[half:], mb)
                (l0, a0), g0 = val_and_grad(st.params, mb0, pol_d, mlh_d, 0.5)
                (l1, a1), g1 = val_and_grad(st.params, mb1, pol_d, mlh_d, 0.5)
                loss = l0 + l1
                pol_loss = a0[0] + a1[0]
                soft_pol_loss = a0[1] + a1[1]
                val_loss = a0[2] + a1[2]
                mlh_loss = a0[3] + a1[3]
                grads = tree_util.tree_map(
                    lambda x, y: x.astype(jnp.float32) + y.astype(jnp.float32), g0, g1
                )
            else:
                (loss, (pol_loss, soft_pol_loss, val_loss, mlh_loss)), grads = val_and_grad(
                    st.params, mb, None, None, 1.0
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
            "step": final_state.step.astype(jnp.float32),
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
        with status_phase(
            "replay", f"allocating replay buffer (capacity={self.cfg['capacity']:,})"
        ):
            self.replay = Replay(self.cfg["capacity"])
        self.step = 0
        self.credit = 0
        self.completed = 0
        self.capped = 0
        self.last_save = None
        self._compiled_train = False
        self._jax = jax
        self._jnp = jnp
        self._tree_util = tree_util

        with status_phase(
            "model",
            f"initializing v2 model parameters "
            f"(width={self.cfg['width']}, blocks={self.cfg['blocks']}) on {device}",
        ) as ph:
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
            ph.done_detail = f"{self.param_count:,} params"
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
        leaves = self._tree_util.tree_leaves(super_batch)
        if leaves and all(isinstance(a, self._jax.Array) for a in leaves):
            sb_dev = super_batch
        else:
            sb_dev = self._tree_util.tree_map(
                lambda a: self._jax.device_put(np.ascontiguousarray(a), self.device), super_batch
            )
        t_compile = None
        if not self._compiled_train:
            t_compile = time.monotonic()
            log_status(
                "jax",
                f"compiling/loading training kernel "
                f"(k_steps={self.k_steps}, batch={self.cfg['batch']})...",
            )
        self.state, metrics_dev = self._train_fn(self.state, sb_dev)
        metrics_np = self._jax.device_get(metrics_dev)
        if t_compile is not None:
            self._compiled_train = True
            log_status(
                "jax",
                f"finished compiling/loading training kernel in "
                f"{format_duration(time.monotonic() - t_compile)}",
            )
        metrics = {k: float(v) for k, v in metrics_np.items()}
        skipped = int(round(metrics["skipped"]))
        advanced = max(0, self.k_steps - skipped)
        self.step = int(round(metrics.pop("step", self.step + advanced)))
        self.credit -= advanced * self.cfg["batch"]
        metrics["advanced"] = advanced
        return metrics

    def snapshot_state(self, lock=None):
        params_np = self._jax.device_get(self.state.params)
        ema_np = self._jax.device_get(self.state.ema_params)
        m_np = self._jax.device_get(self.state.m)
        v_np = self._jax.device_get(self.state.v)
        step_val = int(self._jax.device_get(self.state.step))
        if lock is not None:
            with lock:
                rng_state = self.rng.bit_generator.state
        else:
            rng_state = self.rng.bit_generator.state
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
            "numpy_rng": rng_state,
        }

    def load_snapshot(self, state):
        if state.get("format") != 2:
            raise ValueError(f"JAXTrainer expects checkpoint format 2, got {state.get('format')}")
        with status_phase(
            "checkpoint", f"transferring checkpoint weights and optimizer state to {self.device}"
        ) as ph:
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
                step=self._jax.device_put(
                    self._jnp.array(step_val, dtype=self._jnp.int32), self.device
                ),
            )
            self.step = step_val
            self.credit = int(state["credit"])
            self.completed = int(state["games"])
            self.capped = int(state["capped"])
            if "numpy_rng" in state and state["numpy_rng"] is not None:
                self.rng.bit_generator.state = state["numpy_rng"]
            ph.done_detail = f"step={step_val}"
        if self.store is not None:
            self.replay.restore(self.store.refs, self.store.shards, state["rows"])

    def poll(self, wait=False):
        return self.store.poll(wait=wait) if self.store is not None else True

    def maybe_save(self, now, checkpoint_minutes, lock=None):
        if self.store is None:
            return False
        if self.last_save is None:
            self.last_save = now
        if now - self.last_save >= checkpoint_minutes * 60 and self.store.job is None:
            self.save(lock=lock)
            self.last_save = now
            return True
        return False

    def save(self, lock=None):
        if self.store is None:
            return False
        return self.store.submit(self.snapshot_state(lock=lock), self.replay, already_frozen=True)

    def close(self):
        if self.store is not None:
            self.store.close()


class JAXEvaluator:
    """Async ping-pong fixed-shape JIT leaf evaluator for TPU v5e-1 / v6e-1."""

    def __init__(
        self,
        params,
        compute_dtype,
        cap,
        infer_mode="auto",
        device=None,
        packed_input=True,
        width_buckets=(64, 128, 256),
    ):
        import jax
        import jax.numpy as jnp
        from jax import tree_util

        self._jax = jax
        self._tree_util = tree_util
        self._jnp = jnp
        self.device = device
        self.compute_dtype = compute_dtype
        self.cap = int(cap)
        self.packed_input = bool(packed_input)
        self.width_buckets = tuple(sorted(set(int(w) for w in width_buckets)))
        if self.width_buckets[-1] != MAX_LEGAL:
            self.width_buckets = self.width_buckets + (MAX_LEGAL,)

        def _make_prep_fn(m):
            @jax.jit
            def prep_fn(p):
                return prepare_v2_infer_params(p, compute_dtype=compute_dtype, mode=m)

            return prep_fn

        def _make_infer_fn(w_bucket, m):
            @jax.jit
            def infer_fn(infer_p, states_in, legal_ids_u16):
                ids_slice = legal_ids_u16 if w_bucket == MAX_LEGAL else legal_ids_u16[:, :w_bucket]
                return forward_v2_infer(
                    infer_p,
                    states_in,
                    legal_ids=ids_slice,
                    compute_dtype=compute_dtype,
                    mode=m,
                )

            return infer_fn

        self._compiled_buckets = set()
        self._compiling_buckets = {}
        reused_fns = {}
        reused_params = None

        if infer_mode == "auto":
            if compute_dtype != jnp.bfloat16:
                self.infer_mode = "bf16"
            else:
                probe_bucket = self.width_buckets[0]
                if self.packed_input:
                    probe_s = jax.device_put(np.zeros((self.cap, STATE_BYTES), dtype=np.uint8), device)
                else:
                    probe_s = jax.device_put(np.zeros((self.cap, 8, 8, 64), dtype=np.int8), device)
                probe_a = jax.device_put(
                    np.full((self.cap, MAX_LEGAL), N_ACTIONS, dtype=np.uint16), device
                )
                probe_results = {}
                probe_artifacts = {}
                for cand in ("bf16", "int8"):
                    cand_prep = _make_prep_fn(cand)
                    cand_params = cand_prep(params)
                    cand_fn = _make_infer_fn(probe_bucket, cand)
                    cand_fn(cand_params, probe_s, probe_a).block_until_ready()
                    times = []
                    for _ in range(5):
                        t0 = time.perf_counter()
                        cand_fn(cand_params, probe_s, probe_a).block_until_ready()
                        times.append(time.perf_counter() - t0)
                    med_ms = 1000.0 * float(np.median(times))
                    probe_results[cand] = med_ms
                    probe_artifacts[cand] = (cand_prep, cand_params, cand_fn)
                winner = min(probe_results, key=probe_results.get)
                self.infer_mode = winner
                self._prep_fn, reused_params, winner_fn = probe_artifacts[winner]
                reused_fns[probe_bucket] = winner_fn
                self._compiled_buckets.add(probe_bucket)
                parts = ", ".join(
                    f"{m}={ms:.2f}ms ({self.cap / (ms / 1000.0):.0f} pos/s)"
                    for m, ms in probe_results.items()
                )
                log_status("evaluator", f"auto mode probe: {parts} -> selected {winner}")
        elif infer_mode in INFER_MODES:
            self.infer_mode = infer_mode
        else:
            raise ValueError(f"unknown infer_mode {infer_mode!r}; expected 'auto' or {INFER_MODES}")

        mode = self.infer_mode
        if reused_params is None:
            self._prep_fn = _make_prep_fn(mode)
        with status_phase(
            "evaluator",
            f"preparing JAX evaluator (infer_mode={self.infer_mode}, cap={self.cap}, "
            f"packed_h2d={self.packed_input})",
        ):
            self.params = reused_params if reused_params is not None else self._prep_fn(params)

            if self.packed_input:
                self._s = np.empty((self.cap, STATE_BYTES), dtype=np.uint8)
            else:
                self._s = np.empty((self.cap, 8, 8, 64), dtype=np.int8)
            self._a = np.full((self.cap, MAX_LEGAL), N_ACTIONS, dtype=np.uint16)
            self.total_legal = 0

        self._infer_fns = {
            w: (reused_fns[w] if w in reused_fns else _make_infer_fn(w, mode))
            for w in self.width_buckets
        }
        self._infer_fn = self._infer_fns[MAX_LEGAL]

    def _pick_bucket(self, width):
        for b in self.width_buckets:
            if width <= b:
                return b
        return MAX_LEGAL

    def _prepare_chunk(self, states, legal_ids, widest=None):
        n = states.shape[0]
        src_w = legal_ids.shape[1]
        eff_w = src_w if widest is None else max(1, min(MAX_LEGAL, int(widest)))

        # Zero-copy fast path for slot-owned immutable Fortran buffers.
        if (
            n == self.cap
            and src_w == MAX_LEGAL
            and legal_ids.dtype == np.uint16
            and states.flags.c_contiguous
            and legal_ids.flags.c_contiguous
            and (
                (self.packed_input and states.ndim == 2 and states.shape[1] == STATE_BYTES and states.dtype == np.uint8)
                or (not self.packed_input and states.ndim == 4 and states.dtype == np.int8)
            )
        ):
            return states, legal_ids, eff_w

        if self.packed_input:
            if states.ndim != 2 or states.shape[1] != STATE_BYTES:
                raise ValueError(f"packed_input=True expects (N, {STATE_BYTES}) states, got {states.shape}")
            self._s[:n] = states
        else:
            if states.ndim == 2:
                states = unpack_packed_to_nhwc_np(states)
            self._s[:n] = states
        if n < self.cap:
            self._s[n:] = self._s[n - 1]
        self._a[:n, :src_w] = legal_ids
        if src_w < MAX_LEGAL:
            self._a[:n, src_w:] = N_ACTIONS
        if n < self.cap:
            self._a[n:] = self._a[n - 1]
        return self._s.copy(), self._a.copy(), eff_w

    def submit(self, slot_idx, states, legal_ids, widest=None):
        """Dispatch a slot's leaf batch asynchronously onto the TPU without blocking."""
        n = states.shape[0]
        futures = []
        for base in range(0, n, self.cap):
            end = min(n, base + self.cap)
            s_in, a_in, eff_w = self._prepare_chunk(
                states[base:end], legal_ids[base:end], widest=widest
            )
            bucket = self._pick_bucket(eff_w)
            if bucket not in self._compiled_buckets and bucket not in self._compiling_buckets:
                self._compiling_buckets[bucket] = time.monotonic()
                log_status(
                    "jax",
                    f"compiling/loading inference kernel "
                    f"(bucket={bucket}, infer_mode={self.infer_mode}, batch={self.cap})...",
                )
            fut = self._infer_fns[bucket](self.params, s_in, a_in)
            futures.append((base, end, eff_w, bucket, fut))
        return (slot_idx, futures)

    def is_ready(self, pending):
        """Non-blocking check whether all TPU futures for a pending slot have completed."""
        if pending is None:
            return False
        for _, _, _, _, fut in pending[1]:
            fn = getattr(fut, "is_ready", None)
            if fn is None or not fn():
                return False
        return True

    def finish(self, pending, actors):
        """Block for a submitted TPU future, write results into actor shm, and notify slot."""
        slot_idx, futures = pending
        target = actors.views[slot_idx][2]
        for base, end, eff_w, bucket, fut in futures:
            out = np.asarray(fut)
            if bucket in self._compiling_buckets:
                t0 = self._compiling_buckets.pop(bucket)
                self._compiled_buckets.add(bucket)
                log_status(
                    "jax",
                    f"finished compiling/loading inference kernel (bucket={bucket}) in "
                    f"{format_duration(time.monotonic() - t0)}",
                )
            count = end - base
            target[base:end, :eff_w] = out[:count, :eff_w]
            target[base:end, MAX_LEGAL] = out[:count, bucket]
        if hasattr(actors, "notify_slot"):
            actors.notify_slot(slot_idx)
        else:
            actors.events[slot_idx].set()

    def serve(self, actors, messages):
        """Synchronous gather/scatter fallback (e.g. for tune_search)."""
        rows_per_slot = actors.views[messages[0][0]][0].shape[0]
        width = max(m[1] for m in messages)
        bucket = self._pick_bucket(width)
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
                if not self.packed_input and xs.ndim == 2:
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
            if bucket not in self._compiled_buckets and bucket not in self._compiling_buckets:
                self._compiling_buckets[bucket] = time.monotonic()
                log_status(
                    "jax",
                    f"compiling/loading inference kernel "
                    f"(bucket={bucket}, infer_mode={self.infer_mode}, batch={self.cap})...",
                )
            out = np.asarray(self._infer_fns[bucket](self.params, self._s, self._a))
            if bucket in self._compiling_buckets:
                t0 = self._compiling_buckets.pop(bucket)
                self._compiled_buckets.add(bucket)
                log_status(
                    "jax",
                    f"finished compiling/loading inference kernel (bucket={bucket}) in "
                    f"{format_duration(time.monotonic() - t0)}",
                )
            for idx, src, dst in spans:
                target = actors.views[idx][2]
                target[src, :width] = out[dst, :width]
                target[src, MAX_LEGAL] = out[dst, bucket]
                if src.stop == rows_per_slot:
                    if hasattr(actors, "notify_slot"):
                        actors.notify_slot(idx)
                    else:
                        actors.events[idx].set()
            batches += 1
        return batches

    def sync_weights(self, ema_params):
        # Transform/quantize directly on TPU into fresh buffers safe from donated train steps.
        self.params = self._prep_fn(ema_params)

    def reset_stats(self):
        self.total_legal = 0

    def close(self):
        pass


class BatchPrefetcher:
    """Background daemon thread sampling k*batch rows (and optionally staging on TPU)."""

    def __init__(
        self,
        replay,
        rng,
        batch_size,
        k_steps,
        unpack_fn=None,
        lock=None,
        min_rows=None,
        device=None,
        pack_on_tpu=True,
    ):
        self.replay = replay
        self.rng = rng
        self.batch_size = int(batch_size)
        self.k_steps = int(k_steps)
        self.unpack_fn = unpack_fn or unpack_packed_to_nhwc_np
        self.lock = lock
        self.min_rows = max(1, int(batch_size if min_rows is None else min_rows))
        self.device = device
        self.pack_on_tpu = bool(pack_on_tpu)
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
        k, b = self.k_steps, self.batch_size
        if self.pack_on_tpu:
            # 42.97 MiB packed uint8/uint16 vs 192.66 MiB unpacked int8/int32/fp32 (4.5x smaller H2D).
            batch = {
                "states": np.ascontiguousarray(states_p.reshape(k, b, STATE_BYTES), dtype=np.uint8),
                "actions": np.ascontiguousarray(actions.reshape(k, b, -1), dtype=np.uint16),
                "visits": np.ascontiguousarray(visits.reshape(k, b, -1), dtype=np.uint16),
                "wdl": np.ascontiguousarray(wdl.reshape(k, b, 3), dtype=np.float32),
                "q_root": np.ascontiguousarray(q_root.reshape(k, b), dtype=np.float32),
                "moves_left": np.ascontiguousarray(moves_left.reshape(k, b), dtype=np.uint16),
                "flags": np.ascontiguousarray(flags.reshape(k, b), dtype=np.uint8),
            }
        else:
            states = self.unpack_fn(states_p)
            batch = {
                "states": np.ascontiguousarray(states.reshape(k, b, 8, 8, 64), dtype=np.int8),
                "actions": np.ascontiguousarray(actions.reshape(k, b, -1), dtype=np.int32),
                "visits": np.ascontiguousarray(visits.reshape(k, b, -1), dtype=np.float32),
                "wdl": np.ascontiguousarray(wdl.reshape(k, b, 3), dtype=np.float32),
                "q_root": np.ascontiguousarray(q_root.reshape(k, b), dtype=np.float32),
                "moves_left": np.ascontiguousarray(moves_left.reshape(k, b), dtype=np.float32),
                "flags": np.ascontiguousarray(flags.reshape(k, b), dtype=np.uint8),
            }
        if self.device is not None:
            import jax

            batch = jax.tree_util.tree_map(lambda a: jax.device_put(a, self.device), batch)
        return batch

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

    with status_phase("selftest", "running JAX/PyTorch parity check"):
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

        # Parity check in FP32 on random packed positions (testing on-device unpack too).
        rng = np.random.default_rng(0)
        packed = rng.integers(0, 256, size=(8, 332), dtype=np.uint8)
        with torch.inference_mode():
            t_pol, t_wdl, t_soft, t_mlh = torch_net(torch.from_numpy(packed), return_aux=True)
        params_dev_fp32 = jax.device_put(params_np, device)
        j_pol, j_wdl, j_soft, j_mlh = forward_v2(
            params_dev_fp32, jax.device_put(packed, device), compute_dtype=jnp.float32, return_aux=True
        )
        parity = {
            "policy": float(np.max(np.abs(t_pol.numpy() - np.asarray(j_pol)))),
            "wdl": float(np.max(np.abs(t_wdl.numpy() - np.asarray(j_wdl)))),
            "soft_policy": float(np.max(np.abs(t_soft.numpy() - np.asarray(j_soft)))),
            "mlh": float(np.max(np.abs(t_mlh.numpy() - np.asarray(j_mlh)))),
            "bridge_roundtrip": rt_max_diff,
        }

    # Inference benchmarks across all modes (pure device + host round-trip + parity).
    params_dev = jax.device_put(params_np, device)
    s_inf_host = rng.integers(0, 256, size=(infer_batch, STATE_BYTES), dtype=np.uint8)
    a_inf_host = np.full((infer_batch, MAX_LEGAL), N_ACTIONS, dtype=np.uint16)
    a_inf_host[:, :64] = rng.integers(0, N_ACTIONS, size=(infer_batch, 64), dtype=np.uint16)
    s_inf_dev = jax.device_put(s_inf_host, device)
    a_inf_dev = jax.device_put(a_inf_host, device)
    packed_dev = jax.device_put(packed, device)
    t_pol_np = t_pol.numpy()
    t_wdl_p = torch.softmax(t_wdl, dim=1).numpy()
    t_val_np = t_wdl_p[:, 0] - t_wdl_p[:, 2]
    fwd_flops = fwd_flops_per_pos(width, blocks, key_size, se_channels)

    mode_results = {}
    bench_modes = ("bf16", "int8")
    for m in bench_modes:
        infer_p = prepare_v2_infer_params(params_dev, compute_dtype=compute_dtype, mode=m)
        m_pol, m_wdl = forward_v2_infer(
            infer_p, packed_dev, legal_ids=None, compute_dtype=compute_dtype, mode=m
        )
        m_pol_np = np.asarray(m_pol)
        m_wdl_np = np.asarray(m_wdl)
        m_wdl_p = np.exp(m_wdl_np - np.max(m_wdl_np, axis=1, keepdims=True))
        m_wdl_p /= np.sum(m_wdl_p, axis=1, keepdims=True)
        m_val_np = m_wdl_p[:, 0] - m_wdl_p[:, 2]
        pol_err = float(np.max(np.abs(m_pol_np - t_pol_np)))
        val_mae = float(np.mean(np.abs(m_val_np - t_val_np)))

        ev = JAXEvaluator(
            params_dev, compute_dtype, infer_batch, infer_mode=m, device=device, packed_input=True
        )
        fn64 = ev._infer_fns[64]
        t0 = time.perf_counter()
        fn64(ev.params, s_inf_dev, a_inf_dev).block_until_ready()
        compile_s = time.perf_counter() - t0

        dev_times = []
        for _ in range(10):
            t = time.perf_counter()
            fn64(ev.params, s_inf_dev, a_inf_dev).block_until_ready()
            dev_times.append(time.perf_counter() - t)
        dev_ms = 1000.0 * float(np.median(dev_times))
        dev_pos_s = infer_batch / (dev_ms / 1000.0)
        dev_tflops = dev_pos_s * fwd_flops / 1e12

        rt_times = []
        for _ in range(10):
            t = time.perf_counter()
            np.asarray(fn64(ev.params, s_inf_host, a_inf_host))
            rt_times.append(time.perf_counter() - t)
        rt_ms = 1000.0 * float(np.median(rt_times))
        rt_pos_s = infer_batch / (rt_ms / 1000.0)
        rt_tflops = rt_pos_s * fwd_flops / 1e12

        mode_results[m] = {
            "compile_s": round(compile_s, 2),
            "dev_ms": round(dev_ms, 2),
            "dev_pos_s": round(dev_pos_s, 1),
            "dev_tflops_eq": round(dev_tflops, 1),
            "dev_mfu_pct": round(100.0 * dev_tflops / max(profile["peak_tflops"], 1e-6), 1),
            "rt_ms": round(rt_ms, 2),
            "rt_pos_s": round(rt_pos_s, 1),
            "rt_tflops_eq": round(rt_tflops, 1),
            "pol_max_diff": round(pol_err, 4),
            "val_mae": round(val_mae, 4),
        }
        print(f"infer_bench mode={m} {json.dumps(mode_results[m])}", flush=True)

    primary_mode = min(mode_results, key=lambda m: mode_results[m]["rt_ms"])
    infer_compile_s = mode_results[primary_mode]["compile_s"]
    infer_ms = mode_results[primary_mode]["rt_ms"]
    infer_pos_s = mode_results[primary_mode]["rt_pos_s"]
    infer_tflops = mode_results[primary_mode]["rt_tflops_eq"]
    infer_mfu = 100.0 * infer_tflops / max(profile["peak_tflops"], 1e-6)

    # Train k-steps benchmark (packed uint8/uint16 inputs unpacked on TPU).
    with status_phase(
        "selftest",
        f"compiling and benchmarking training kernel (k_steps={k_steps}, batch={train_batch})",
    ):
        train_fn = make_train_k_steps_fn(cfg, compute_dtype, k_steps, donate_batch=False)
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
            "states": jnp.zeros((k_steps, train_batch, STATE_BYTES), dtype=jnp.uint8),
            "actions": jnp.tile(jnp.arange(MAX_LEGAL, dtype=jnp.uint16), (k_steps, train_batch, 1)),
            "visits": jnp.ones((k_steps, train_batch, MAX_LEGAL), dtype=jnp.uint16),
            "wdl": jnp.full((k_steps, train_batch, 3), 1.0 / 3.0, dtype=jnp.float32),
            "q_root": jnp.zeros((k_steps, train_batch), dtype=jnp.float32),
            "moves_left": jnp.full((k_steps, train_batch), 40, dtype=jnp.uint16),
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
        "infer_modes": mode_results,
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
