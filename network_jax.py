"""Pure JAX/NumPy implementation of ChessNetV2 for TPU v5e-1 / v6e-1.

Imports ``jax`` and ``torch`` lazily so pure-NumPy helpers (parameter init,
unpacking, FLOP estimation, and the parameter bridge) work anywhere without
JAX, Flax, or Optax installed.
"""

import math
import os

import numpy as np

from encoding import ACTIONS, N_ACTIONS, STATE_BYTES

PAIR_IDX = np.array([64 * a + b for a, b, p in ACTIONS], dtype=np.int32)
PROMO_FROM_IDX = np.array([(p - 2) * 64 + a for a, b, p in ACTIONS if p], dtype=np.int32)
PROMO_TO_IDX = np.array([(p - 2) * 64 + b for a, b, p in ACTIONS if p], dtype=np.int32)
BITS = np.arange(8, dtype=np.uint8)

INPUT_SCALE = np.zeros(64, dtype=np.float32)
INPUT_SCALE[:40] = 1.0
INPUT_SCALE[40:46] = 1.0 / 8.0
INPUT_SCALE[46] = 1.0 / 100.0
INPUT_SCALE[47:52] = 1.0 / 8.0

_POLICY_HEAD_NAMES = ("qk", "promo_from", "promo_to", "soft_qk", "soft_promo_from", "soft_promo_to")
_DENSE_NAMES = ("val_fc1", "val_fc2", "mlh_fc")


def resolve_v2_dims(width=256, blocks=12, key_size=None, se_channels=None):
    key_size = key_size or max(64, width // 4)
    se_channels = se_channels or max(64, width // 4)
    soft_key_size = max(32, key_size // 2)
    return int(width), int(blocks), int(key_size), int(se_channels), int(soft_key_size)


def _kaiming_uniform(rng, shape, fan_in, scale=1.0):
    bound = (1.0 / math.sqrt(fan_in)) * scale
    return rng.uniform(-bound, bound, size=shape).astype(np.float32)


def _bias_uniform(rng, out_dim, fan_in):
    bound = 1.0 / math.sqrt(fan_in)
    return rng.uniform(-bound, bound, size=(out_dim,)).astype(np.float32)


def init_v2_params(width=256, blocks=12, key_size=None, se_channels=None, seed=1234):
    """Initialize ChessNetV2 parameters as a nested dict of float32 NumPy arrays (HWIO/IO)."""
    width, blocks, key_size, se_channels, soft_key_size = resolve_v2_dims(
        width, blocks, key_size, se_channels
    )
    rng = np.random.default_rng(seed)
    res_scale = 1.0 / math.sqrt(2.0 * max(1, blocks))

    def conv_params(kh, kw, cin, cout, bias=True, scale=1.0):
        fan_in = cin * kh * kw
        p = {"w": _kaiming_uniform(rng, (kh, kw, cin, cout), fan_in, scale=scale)}
        if bias:
            p["b"] = _bias_uniform(rng, cout, fan_in)
        return p

    def dense_params(cin, cout, zeros=False):
        if zeros:
            return {
                "w": np.zeros((cin, cout), dtype=np.float32),
                "b": np.zeros((cout,), dtype=np.float32),
            }
        return {
            "w": _kaiming_uniform(rng, (cin, cout), cin),
            "b": _bias_uniform(rng, cout, cin),
        }

    def norm_params(channels):
        return {
            "gamma": np.ones((channels,), dtype=np.float32),
            "beta": np.zeros((channels,), dtype=np.float32),
        }

    tower = []
    for _ in range(blocks):
        se1 = dense_params(2 * width, se_channels)
        tower.append(
            {
                "norm1": norm_params(width),
                "conv1": conv_params(3, 3, width, width),
                "norm2": norm_params(width),
                "conv2": conv_params(3, 3, width, width, scale=res_scale),
                "se": {
                    "fc1_w": se1["w"],
                    "fc1_b": se1["b"],
                    "fc2_w": np.zeros((se_channels, 2 * width), dtype=np.float32),
                    "fc2_b": np.zeros((2 * width,), dtype=np.float32),
                },
            }
        )

    return {
        "stem": conv_params(3, 3, 64, width),
        "tower": tower,
        "final_norm": norm_params(width),
        "qk": conv_params(1, 1, width, 2 * key_size),
        "promo_from": conv_params(1, 1, width, 4),
        "promo_to": conv_params(1, 1, width, 4),
        "soft_qk": conv_params(1, 1, width, 2 * soft_key_size),
        "soft_promo_from": conv_params(1, 1, width, 4),
        "soft_promo_to": conv_params(1, 1, width, 4),
        "val_conv": conv_params(1, 1, width, 8, bias=False),
        "val_norm": norm_params(8),
        "val_fc1": dense_params(512, 128),
        "val_fc2": dense_params(128, 3),
        "mlh_fc": dense_params(128, 1),
    }


def forward_v2(params, x_nhwc_int8, compute_dtype=None, return_aux=False):
    """Pure-JAX forward pass for ChessNetV2 using native NHWC/HWIO TPU convolutions.

    Returns ``(policy, wdl_logits)`` when ``return_aux=False`` or
    ``(policy, wdl_logits, soft_policy, mlh)`` when ``return_aux=True``.
    """
    import jax
    import jax.numpy as jnp
    from jax import lax

    dtype = jnp.bfloat16 if compute_dtype is None else compute_dtype
    input_scale = jnp.asarray(INPUT_SCALE, dtype=dtype)
    pair_idx = jnp.asarray(PAIR_IDX, dtype=jnp.int32)
    promo_from_idx = jnp.asarray(PROMO_FROM_IDX, dtype=jnp.int32)
    promo_to_idx = jnp.asarray(PROMO_TO_IDX, dtype=jnp.int32)

    def conv(x, w, b=None, padding="SAME"):
        y = lax.conv_general_dilated(
            x,
            w.astype(dtype),
            window_strides=(1, 1),
            padding=padding,
            dimension_numbers=("NHWC", "HWIO", "NHWC"),
        )
        if b is not None:
            y = y + b.astype(dtype)
        return y

    def rmsnorm(x, p, eps=1e-6):
        x_f = x.astype(jnp.float32)
        rms = jnp.sqrt(jnp.mean(jnp.square(x_f), axis=-1, keepdims=True) + eps)
        out = (x_f / rms) * p["gamma"].astype(jnp.float32) + p["beta"].astype(jnp.float32)
        return out.astype(x.dtype)

    def se_block(x, p):
        mean = jnp.mean(x, axis=(1, 2))
        mx = jnp.max(x, axis=(1, 2))
        g = jnp.concatenate((mean, mx), axis=-1)
        h_se = jax.nn.relu(g @ p["fc1_w"].astype(dtype) + p["fc1_b"].astype(dtype))
        sb = h_se @ p["fc2_w"].astype(dtype) + p["fc2_b"].astype(dtype)
        s, b = jnp.split(sb, 2, axis=-1)
        return x * jax.nn.sigmoid(s[:, None, None, :]) + b[:, None, None, :]

    def policy_head(h, qk_p, pf_p, pt_p):
        b = h.shape[0]
        qk_out = conv(h, qk_p["w"], qk_p["b"], padding="VALID")
        key_size = qk_out.shape[-1] // 2
        scale = key_size**-0.5
        q, k = jnp.split(qk_out.reshape(b, 64, 2 * key_size).astype(jnp.float32), 2, axis=-1)
        # TPU major-axis gather: transpose so the 4096/256/1880 index axis is axis 0.
        logits_4096 = jnp.matmul(q, jnp.swapaxes(k, -1, -2)).reshape(b, 4096)
        logits_t = jnp.transpose(logits_4096, (1, 0))
        pairs_t = jnp.take(logits_t, pair_idx, axis=0) * scale

        pf_nhwc = conv(h, pf_p["w"], pf_p["b"], padding="VALID").astype(jnp.float32)
        pt_nhwc = conv(h, pt_p["w"], pt_p["b"], padding="VALID").astype(jnp.float32)
        pf_t = jnp.transpose(pf_nhwc, (3, 1, 2, 0)).reshape(256, b)
        pt_t = jnp.transpose(pt_nhwc, (3, 1, 2, 0)).reshape(256, b)
        promo_off_t = jnp.take(pf_t, promo_from_idx, axis=0) + jnp.take(pt_t, promo_to_idx, axis=0)

        policy_t = jnp.concatenate((pairs_t[:-88], pairs_t[-88:] + promo_off_t), axis=0)
        return jnp.transpose(policy_t, (1, 0))

    x = x_nhwc_int8.astype(dtype) * input_scale
    h = conv(x, params["stem"]["w"], params["stem"]["b"], padding="SAME")
    for blk in params["tower"]:
        r = jax.nn.relu(rmsnorm(h, blk["norm1"]))
        r = conv(r, blk["conv1"]["w"], blk["conv1"]["b"], padding="SAME")
        r = jax.nn.relu(rmsnorm(r, blk["norm2"]))
        r = conv(r, blk["conv2"]["w"], blk["conv2"]["b"], padding="SAME")
        r = se_block(r, blk["se"])
        h = h + r
    h = jax.nn.relu(rmsnorm(h, params["final_norm"]))

    policy = policy_head(h, params["qk"], params["promo_from"], params["promo_to"])

    b = h.shape[0]
    vh_nhwc = jax.nn.relu(
        rmsnorm(conv(h, params["val_conv"]["w"], None, padding="VALID"), params["val_norm"])
    )
    # Transpose back to NCHW order before flattening to match PyTorch nn.Flatten() exactly.
    vh = jnp.transpose(vh_nhwc, (0, 3, 1, 2)).reshape(b, 512)
    vh = jax.nn.relu(vh @ params["val_fc1"]["w"].astype(dtype) + params["val_fc1"]["b"].astype(dtype))
    wdl = (vh @ params["val_fc2"]["w"].astype(dtype) + params["val_fc2"]["b"].astype(dtype)).astype(
        jnp.float32
    )

    if not return_aux:
        return policy, wdl

    soft_policy = policy_head(
        h, params["soft_qk"], params["soft_promo_from"], params["soft_promo_to"]
    )
    mlh_raw = (
        vh @ params["mlh_fc"]["w"].astype(dtype) + params["mlh_fc"]["b"].astype(dtype)
    ).astype(jnp.float32)
    mlh = jax.nn.softplus(mlh_raw).squeeze(-1)
    return policy, wdl, soft_policy, mlh


def unpack_packed_to_nhwc_np(packed_u8):
    """Unpack ``(B, 332)`` uint8 packed states into ``(B, 8, 8, 64)`` int8 NHWC arrays."""
    packed = np.asarray(packed_u8, dtype=np.uint8)
    n = packed.shape[0]
    if packed.ndim != 2 or packed.shape[1] != STATE_BYTES:
        raise ValueError(f"expected shape (B, {STATE_BYTES}), got {packed.shape}")
    out = np.zeros((n, 8, 8, 64), dtype=np.int8)
    masks = ((packed[:, :320, None] >> BITS) & 1).reshape(n, 40, 8, 8).astype(np.int8)
    out[:, :, :, :40] = np.transpose(masks, (0, 2, 3, 1))
    scalars = packed[:, 320:].view(np.int8).reshape(n, 1, 1, 12)
    out[:, :, :, 40:52] = scalars
    return out


def unpack_packed_to_nhwc_jax(packed_u8):
    """JAX fallback unpacker: ``(B, 332)`` uint8 -> ``(B, 8, 8, 64)`` int8 NHWC."""
    import jax.numpy as jnp

    n = packed_u8.shape[0]
    bits = jnp.asarray(BITS, dtype=jnp.uint8)
    masks = ((packed_u8[:, :320, None] >> bits) & 1).reshape(n, 40, 8, 8).astype(jnp.int8)
    planes = jnp.transpose(masks, (0, 2, 3, 1))
    raw = packed_u8[:, 320:].astype(jnp.int32)
    scalars = jnp.where(raw >= 128, raw - 256, raw).astype(jnp.int8).reshape(n, 1, 1, 12)
    scalars = jnp.broadcast_to(scalars, (n, 8, 8, 12))
    zeros = jnp.zeros((n, 8, 8, 12), dtype=jnp.int8)
    return jnp.concatenate((planes, scalars, zeros), axis=-1)


def _to_torch(arr):
    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    import torch

    return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).clone()


def _to_np(tensor):
    return np.ascontiguousarray(tensor.detach().cpu().float().numpy(), dtype=np.float32)


def jax_params_to_torch_state_dict(params):
    """Convert native HWIO/IO JAX/NumPy params dict into a PyTorch ChessNetV2 state_dict."""
    sd = {
        "stem.weight": _to_torch(np.transpose(params["stem"]["w"], (3, 2, 0, 1))),
        "stem.bias": _to_torch(params["stem"]["b"]),
    }
    for i, blk in enumerate(params["tower"]):
        pfx = f"tower.{i}"
        for nname in ("norm1", "norm2"):
            sd[f"{pfx}.{nname}.gamma"] = _to_torch(blk[nname]["gamma"].reshape(1, -1, 1, 1))
            sd[f"{pfx}.{nname}.beta"] = _to_torch(blk[nname]["beta"].reshape(1, -1, 1, 1))
        for cname in ("conv1", "conv2"):
            sd[f"{pfx}.{cname}.weight"] = _to_torch(np.transpose(blk[cname]["w"], (3, 2, 0, 1)))
            sd[f"{pfx}.{cname}.bias"] = _to_torch(blk[cname]["b"])
        sd[f"{pfx}.se.fc1.weight"] = _to_torch(blk["se"]["fc1_w"].T)
        sd[f"{pfx}.se.fc1.bias"] = _to_torch(blk["se"]["fc1_b"])
        sd[f"{pfx}.se.fc2.weight"] = _to_torch(blk["se"]["fc2_w"].T)
        sd[f"{pfx}.se.fc2.bias"] = _to_torch(blk["se"]["fc2_b"])

    sd["final_norm.gamma"] = _to_torch(params["final_norm"]["gamma"].reshape(1, -1, 1, 1))
    sd["final_norm.beta"] = _to_torch(params["final_norm"]["beta"].reshape(1, -1, 1, 1))

    for name in _POLICY_HEAD_NAMES:
        sd[f"{name}.weight"] = _to_torch(np.transpose(params[name]["w"], (3, 2, 0, 1)))
        sd[f"{name}.bias"] = _to_torch(params[name]["b"])

    sd["val_conv.weight"] = _to_torch(np.transpose(params["val_conv"]["w"], (3, 2, 0, 1)))
    sd["val_norm.gamma"] = _to_torch(params["val_norm"]["gamma"].reshape(1, -1, 1, 1))
    sd["val_norm.beta"] = _to_torch(params["val_norm"]["beta"].reshape(1, -1, 1, 1))

    for name in _DENSE_NAMES:
        sd[f"{name}.weight"] = _to_torch(params[name]["w"].T)
        sd[f"{name}.bias"] = _to_torch(params[name]["b"])

    return sd


def torch_state_dict_to_jax_params(state_dict):
    """Exact inverse of :func:`jax_params_to_torch_state_dict`."""
    block_ids = sorted(
        int(k.split(".")[1])
        for k in state_dict
        if k.startswith("tower.") and k.endswith(".conv1.weight")
    )
    if block_ids != list(range(len(block_ids))):
        raise ValueError(f"non-contiguous tower block indices: {block_ids}")

    tower = []
    for i in block_ids:
        pfx = f"tower.{i}"
        tower.append(
            {
                "norm1": {
                    "gamma": _to_np(state_dict[f"{pfx}.norm1.gamma"]).reshape(-1),
                    "beta": _to_np(state_dict[f"{pfx}.norm1.beta"]).reshape(-1),
                },
                "conv1": {
                    "w": np.ascontiguousarray(
                        np.transpose(_to_np(state_dict[f"{pfx}.conv1.weight"]), (2, 3, 1, 0))
                    ),
                    "b": _to_np(state_dict[f"{pfx}.conv1.bias"]),
                },
                "norm2": {
                    "gamma": _to_np(state_dict[f"{pfx}.norm2.gamma"]).reshape(-1),
                    "beta": _to_np(state_dict[f"{pfx}.norm2.beta"]).reshape(-1),
                },
                "conv2": {
                    "w": np.ascontiguousarray(
                        np.transpose(_to_np(state_dict[f"{pfx}.conv2.weight"]), (2, 3, 1, 0))
                    ),
                    "b": _to_np(state_dict[f"{pfx}.conv2.bias"]),
                },
                "se": {
                    "fc1_w": np.ascontiguousarray(_to_np(state_dict[f"{pfx}.se.fc1.weight"]).T),
                    "fc1_b": _to_np(state_dict[f"{pfx}.se.fc1.bias"]),
                    "fc2_w": np.ascontiguousarray(_to_np(state_dict[f"{pfx}.se.fc2.weight"]).T),
                    "fc2_b": _to_np(state_dict[f"{pfx}.se.fc2.bias"]),
                },
            }
        )

    params = {
        "stem": {
            "w": np.ascontiguousarray(np.transpose(_to_np(state_dict["stem.weight"]), (2, 3, 1, 0))),
            "b": _to_np(state_dict["stem.bias"]),
        },
        "tower": tower,
        "final_norm": {
            "gamma": _to_np(state_dict["final_norm.gamma"]).reshape(-1),
            "beta": _to_np(state_dict["final_norm.beta"]).reshape(-1),
        },
    }
    for name in _POLICY_HEAD_NAMES:
        params[name] = {
            "w": np.ascontiguousarray(
                np.transpose(_to_np(state_dict[f"{name}.weight"]), (2, 3, 1, 0))
            ),
            "b": _to_np(state_dict[f"{name}.bias"]),
        }

    params["val_conv"] = {
        "w": np.ascontiguousarray(np.transpose(_to_np(state_dict["val_conv.weight"]), (2, 3, 1, 0)))
    }
    params["val_norm"] = {
        "gamma": _to_np(state_dict["val_norm.gamma"]).reshape(-1),
        "beta": _to_np(state_dict["val_norm.beta"]).reshape(-1),
    }
    for name in _DENSE_NAMES:
        params[name] = {
            "w": np.ascontiguousarray(_to_np(state_dict[f"{name}.weight"]).T),
            "b": _to_np(state_dict[f"{name}.bias"]),
        }

    return params


def count_params(tree):
    """Count total scalar parameters in a nested dict/list pytree of arrays."""
    if isinstance(tree, dict):
        return sum(count_params(v) for v in tree.values())
    if isinstance(tree, (list, tuple)):
        return sum(count_params(v) for v in tree)
    return int(np.prod(tree.shape))


def fwd_flops_per_pos(width, blocks, key_size=None, se_channels=None):
    """Estimate forward-pass FLOPs (2 * MACs) per chess position for ChessNetV2."""
    width, blocks, key_size, se_channels, soft_key_size = resolve_v2_dims(
        width, blocks, key_size, se_channels
    )
    spatial = 64
    flops = 2 * spatial * 3 * 3 * 64 * width  # stem
    block_flops = (
        2 * spatial * 3 * 3 * width * width * 2  # conv1 + conv2
        + 2 * (2 * width) * se_channels * 2  # se fc1 + fc2
    )
    flops += blocks * block_flops
    # Policy + soft policy heads (1x1 QK conv, Q@K matmul, promo_from/promo_to convs)
    flops += 2 * spatial * width * (2 * key_size) + 2 * spatial * spatial * key_size
    flops += 2 * spatial * width * (2 * soft_key_size) + 2 * spatial * spatial * soft_key_size
    flops += 2 * 4 * spatial * width * 4  # 4 promo convs (from/to x hard/soft)
    # Value + MLH head
    flops += 2 * spatial * width * 8
    flops += 2 * 512 * 128 + 2 * 128 * 3 + 2 * 128 * 1
    return float(flops)


def estimate_flops_per_pos(width, blocks, key_size=None, se_channels=None, train=True):
    """Estimate FLOPs per position (3x forward for a full train step)."""
    fwd = fwd_flops_per_pos(width, blocks, key_size=key_size, se_channels=se_channels)
    return 3.0 * fwd if train else fwd
