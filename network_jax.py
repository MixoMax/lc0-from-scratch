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
INFER_MODES = ("bf16", "winograd", "int8", "winograd-int8")

_WINO_G = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.5, 0.5, 0.5],
        [0.5, -0.5, 0.5],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float32,
)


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


def forward_v2(params, x_in, compute_dtype=None, return_aux=False):
    """Pure-JAX forward pass for ChessNetV2 using native NHWC/HWIO TPU convolutions.

    ``x_in`` may be either packed ``(B, 332)`` uint8 states (unpacked on-device)
    or ``(B, 8, 8, 64)`` int8 NHWC tensors.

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
    x_nhwc_int8 = unpack_packed_to_nhwc_jax(x_in) if x_in.ndim == 2 else x_in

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
        inv_rms = lax.rsqrt(jnp.mean(jnp.square(x_f), axis=-1, keepdims=True) + eps)
        out = (x_f * inv_rms) * p["gamma"].astype(jnp.float32) + p["beta"].astype(jnp.float32)
        return out.astype(x.dtype)

    def se_block(x, p):
        mean = jnp.mean(x, axis=(1, 2))
        mx = jnp.max(x, axis=(1, 2))
        g = jnp.concatenate((mean, mx), axis=-1)
        h_se = jax.nn.relu(g @ p["fc1_w"].astype(dtype) + p["fc1_b"].astype(dtype))
        sb = h_se @ p["fc2_w"].astype(dtype) + p["fc2_b"].astype(dtype)
        s, b = jnp.split(sb, 2, axis=-1)
        return x * jax.nn.sigmoid(s[:, None, None, :]) + b[:, None, None, :]

    def policy_from_parts(qk_flat, pf_flat, pt_flat, key_size, b_sz):
        scale = key_size**-0.5
        q, k = jnp.split(qk_flat.astype(dtype), 2, axis=-1)
        # TPU major-axis gather: transpose so the 4096/256/1880 index axis is axis 0.
        logits_4096 = jnp.matmul(
            q, jnp.swapaxes(k, -1, -2), preferred_element_type=jnp.float32
        ).reshape(b_sz, 4096)
        logits_t = jnp.transpose(logits_4096, (1, 0))
        pairs_t = jnp.take(logits_t, pair_idx, axis=0) * scale

        pf_nhwc = pf_flat.reshape(b_sz, 8, 8, 4).astype(jnp.float32)
        pt_nhwc = pt_flat.reshape(b_sz, 8, 8, 4).astype(jnp.float32)
        pf_t = jnp.transpose(pf_nhwc, (3, 1, 2, 0)).reshape(256, b_sz)
        pt_t = jnp.transpose(pt_nhwc, (3, 1, 2, 0)).reshape(256, b_sz)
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

    # Fuse all 1x1 head convs into a single dense matmul so h is read once instead of 4x/7x.
    b = h.shape[0]
    c_dim = h.shape[3]
    key_size = int(params["qk"]["w"].shape[-1] // 2)
    h_flat = h.reshape(b, 64, c_dim)

    w_parts = [
        params["qk"]["w"][0, 0].astype(dtype),
        params["promo_from"]["w"][0, 0].astype(dtype),
        params["promo_to"]["w"][0, 0].astype(dtype),
        params["val_conv"]["w"][0, 0].astype(dtype),
    ]
    b_parts = [
        params["qk"]["b"].astype(dtype),
        params["promo_from"]["b"].astype(dtype),
        params["promo_to"]["b"].astype(dtype),
        jnp.zeros((8,), dtype=dtype),
    ]
    if return_aux:
        soft_key_size = int(params["soft_qk"]["w"].shape[-1] // 2)
        w_parts.extend(
            (
                params["soft_qk"]["w"][0, 0].astype(dtype),
                params["soft_promo_from"]["w"][0, 0].astype(dtype),
                params["soft_promo_to"]["w"][0, 0].astype(dtype),
            )
        )
        b_parts.extend(
            (
                params["soft_qk"]["b"].astype(dtype),
                params["soft_promo_from"]["b"].astype(dtype),
                params["soft_promo_to"]["b"].astype(dtype),
            )
        )
    heads_w = jnp.concatenate(w_parts, axis=1)
    heads_b = jnp.concatenate(b_parts, axis=0)
    fused = h_flat @ heads_w + heads_b

    o1 = 2 * key_size
    o2 = o1 + 4
    o3 = o2 + 4
    o4 = o3 + 8
    if not return_aux:
        qk_flat, pf_flat, pt_flat, vc_flat = jnp.split(fused, (o1, o2, o3), axis=-1)
    else:
        o5 = o4 + 2 * soft_key_size
        o6 = o5 + 4
        qk_flat, pf_flat, pt_flat, vc_flat, sqk_flat, spf_flat, spt_flat = jnp.split(
            fused, (o1, o2, o3, o4, o5, o6), axis=-1
        )

    policy = policy_from_parts(qk_flat, pf_flat, pt_flat, key_size, b)

    vh_nhwc = jax.nn.relu(rmsnorm(vc_flat.reshape(b, 8, 8, 8), params["val_norm"]))
    # Transpose back to NCHW order before flattening to match PyTorch nn.Flatten() exactly.
    vh = jnp.transpose(vh_nhwc, (0, 3, 1, 2)).reshape(b, 512)
    vh = jax.nn.relu(vh @ params["val_fc1"]["w"].astype(dtype) + params["val_fc1"]["b"].astype(dtype))
    wdl = (vh @ params["val_fc2"]["w"].astype(dtype) + params["val_fc2"]["b"].astype(dtype)).astype(
        jnp.float32
    )

    if not return_aux:
        return policy, wdl

    soft_policy = policy_from_parts(sqk_flat, spf_flat, spt_flat, soft_key_size, b)
    mlh_raw = (
        vh @ params["mlh_fc"]["w"].astype(dtype) + params["mlh_fc"]["b"].astype(dtype)
    ).astype(jnp.float32)
    mlh = jax.nn.softplus(mlh_raw).squeeze(-1)
    return policy, wdl, soft_policy, mlh


def prepare_v2_infer_params(params, compute_dtype=None, mode="winograd-int8"):
    """Pre-cast, fold INPUT_SCALE, fuse 1x1 heads, and optionally Winograd/INT8-quantize tower weights.

    Leaves training checkpoints and parameters completely untouched; the returned dict
    is strictly for ``forward_v2_infer``.
    """
    if mode not in INFER_MODES:
        raise ValueError(f"unknown infer mode {mode!r}; expected one of {INFER_MODES}")

    import jax
    import jax.numpy as jnp
    from jax import lax

    dtype = jnp.bfloat16 if compute_dtype is None else compute_dtype
    input_scale = jnp.asarray(INPUT_SCALE, dtype=jnp.float32)[None, None, :, None]
    wino_g = jnp.asarray(_WINO_G, dtype=jnp.float32)

    stem_w = (params["stem"]["w"].astype(jnp.float32) * input_scale).astype(dtype)
    stem_b = params["stem"]["b"].astype(dtype)

    def prep_conv(cp, norm_p=None):
        w_f32 = cp["w"].astype(jnp.float32)
        b_f32 = cp["b"].astype(jnp.float32)
        if mode == "bf16":
            return {"w": w_f32.astype(dtype), "b": b_f32.astype(dtype)}
        if mode == "winograd":
            c_in, c_out = w_f32.shape[2], w_f32.shape[3]
            u = jnp.einsum("ik,klcd,jl->ijcd", wino_g, w_f32, wino_g).reshape(16, c_in, c_out)
            return {"u": u.astype(dtype), "b": b_f32.astype(dtype)}
        if mode == "int8":
            # Fused static-scale asymmetric INT8 (k_scale=4.5): eliminates runtime max reduction,
            # division, intermediate BF16 write/read, and runtime zero-point addition.
            c_in = w_f32.shape[2]
            gamma = norm_p["gamma"].astype(jnp.float32)
            beta = norm_p["beta"].astype(jnp.float32)
            clip_val = jnp.maximum(4.5 * jnp.max(jnp.abs(gamma)) + jnp.max(jax.nn.relu(beta)), 1e-4)
            sa = clip_val / 255.0
            sw = jnp.maximum(jnp.max(jnp.abs(w_f32), axis=(0, 1, 2), keepdims=True), 1e-8) / 127.0
            wq = jnp.clip(jnp.round(w_f32 / sw), -127.0, 127.0).astype(jnp.int8)
            ones = jnp.ones((1, 8, 8, c_in), dtype=jnp.float32)
            zp_corr = 128.0 * lax.conv_general_dilated(
                ones,
                wq.astype(jnp.float32),
                window_strides=(1, 1),
                padding="SAME",
                dimension_numbers=("NHWC", "HWIO", "NHWC"),
            )
            sw_fused = (sa * sw).astype(jnp.float32)
            b_eff = (zp_corr * sw_fused + b_f32).astype(jnp.float32)
            return {"wq": wq, "sw_fused": sw_fused, "b_eff": b_eff}
        # winograd-int8: per-tile-position & per-output-channel symmetric INT8 quantization
        c_in, c_out = w_f32.shape[2], w_f32.shape[3]
        u = jnp.einsum("ik,klcd,jl->ijcd", wino_g, w_f32, wino_g).reshape(16, c_in, c_out)
        sw = jnp.maximum(jnp.max(jnp.abs(u), axis=1, keepdims=True), 1e-8) / 127.0
        uq = jnp.clip(jnp.round(u / sw), -127.0, 127.0).astype(jnp.int8)
        return {"uq": uq, "sw": sw.astype(jnp.float32), "b": b_f32.astype(dtype)}

    def prep_norm(np_p):
        gamma = np_p["gamma"].astype(jnp.float32)
        beta = np_p["beta"].astype(jnp.float32)
        return {"gamma": gamma, "beta": beta, "beta_dt": beta.astype(dtype)}

    def prep_norm_int8(np_p):
        gamma = np_p["gamma"].astype(jnp.float32)
        beta = np_p["beta"].astype(jnp.float32)
        clip_val = jnp.maximum(4.5 * jnp.max(jnp.abs(gamma)) + jnp.max(jax.nn.relu(beta)), 1e-4)
        sa = clip_val / 255.0
        return {
            "gamma_q": (gamma / sa).astype(jnp.float32),
            "beta_q": (beta / sa - 128.0).astype(jnp.float32),
        }

    tower = []
    for blk in params["tower"]:
        n1 = prep_norm_int8(blk["norm1"]) if mode == "int8" else prep_norm(blk["norm1"])
        n2 = prep_norm_int8(blk["norm2"]) if mode == "int8" else prep_norm(blk["norm2"])
        tower.append(
            {
                "norm1": n1,
                "conv1": prep_conv(blk["conv1"], norm_p=blk["norm1"]),
                "norm2": n2,
                "conv2": prep_conv(blk["conv2"], norm_p=blk["norm2"]),
                "se": {
                    "fc1_w": blk["se"]["fc1_w"].astype(dtype),
                    "fc1_b": blk["se"]["fc1_b"].astype(dtype),
                    "fc2_w": blk["se"]["fc2_w"].astype(dtype),
                    "fc2_b": blk["se"]["fc2_b"].astype(dtype),
                },
            }
        )

    # Fuse the four inference 1x1 head convs into one dense matmul: C -> (2K + 4 + 4 + 8)
    qk_w = params["qk"]["w"][0, 0].astype(jnp.float32)
    pf_w = params["promo_from"]["w"][0, 0].astype(jnp.float32)
    pt_w = params["promo_to"]["w"][0, 0].astype(jnp.float32)
    vc_w = params["val_conv"]["w"][0, 0].astype(jnp.float32)
    heads_w = jnp.concatenate((qk_w, pf_w, pt_w, vc_w), axis=1).astype(dtype)
    heads_b = jnp.concatenate(
        (
            params["qk"]["b"].astype(jnp.float32),
            params["promo_from"]["b"].astype(jnp.float32),
            params["promo_to"]["b"].astype(jnp.float32),
            jnp.zeros((8,), dtype=jnp.float32),
        ),
        axis=0,
    ).astype(dtype)
    return {
        "stem": {"w": stem_w, "b": stem_b},
        "tower": tower,
        "final_norm": prep_norm(params["final_norm"]),
        "heads": {"w": heads_w, "b": heads_b},
        "val_norm": prep_norm(params["val_norm"]),
        "val_fc1": {
            "w": params["val_fc1"]["w"].astype(dtype),
            "b": params["val_fc1"]["b"].astype(dtype),
        },
        "val_fc2": {
            "w": params["val_fc2"]["w"].astype(dtype),
            "b": params["val_fc2"]["b"].astype(dtype),
        },
    }


def forward_v2_infer(
    infer_params,
    x_in,
    legal_ids=None,
    compute_dtype=None,
    mode="winograd-int8",
    chunk_size=256,
):
    """High-throughput TPU v5e-1 inference pass for ChessNetV2.

    Supports pre-packed ``(B, 332)`` uint8 states (unpacked on TPU) or
    ``(B, 8, 8, 64)`` int8 NHWC inputs. When ``legal_ids`` is provided,
    returns ``(B, W + 1)`` float32 containing softmaxed legal priors and W-L value.
    When ``legal_ids`` is ``None``, returns ``(policy_logits, wdl_logits)``.
    """
    if mode not in INFER_MODES:
        raise ValueError(f"unknown infer mode {mode!r}; expected one of {INFER_MODES}")

    import jax
    import jax.numpy as jnp
    from jax import lax

    dtype = jnp.bfloat16 if compute_dtype is None else compute_dtype
    pair_idx = jnp.asarray(PAIR_IDX, dtype=jnp.int32)
    promo_from_idx = jnp.asarray(PROMO_FROM_IDX, dtype=jnp.int32)
    promo_to_idx = jnp.asarray(PROMO_TO_IDX, dtype=jnp.int32)
    heads_out_dim = int(infer_params["heads"]["w"].shape[1])
    if heads_out_dim <= 16 or (heads_out_dim - 16) % 2 != 0:
        raise ValueError(f"unexpected fused heads output dim {heads_out_dim}")
    key_size = (heads_out_dim - 16) // 2
    scale = key_size**-0.5

    def rmsnorm(x, p, eps=1e-6):
        inv_rms = lax.rsqrt(jnp.mean(jnp.square(x.astype(jnp.float32)), axis=-1, keepdims=True) + eps)
        return x * (inv_rms * p["gamma"]).astype(x.dtype) + p["beta_dt"]

    def rmsnorm_relu_int8(x, p, eps=1e-6):
        x_f = x.astype(jnp.float32)
        inv_rms = lax.rsqrt(jnp.mean(jnp.square(x_f), axis=-1, keepdims=True) + eps)
        q = jnp.clip(jnp.round((x_f * inv_rms) * p["gamma_q"] + p["beta_q"]), -128.0, 127.0)
        return q.astype(jnp.int8)

    def se_block(x, p):
        mean = jnp.mean(x, axis=(1, 2))
        mx = jnp.max(x, axis=(1, 2))
        g = jnp.concatenate((mean, mx), axis=-1)
        h_se = jax.nn.relu(g @ p["fc1_w"] + p["fc1_b"])
        sb = h_se @ p["fc2_w"] + p["fc2_b"]
        s, b_se = jnp.split(sb, 2, axis=-1)
        return x * jax.nn.sigmoid(s[:, None, None, :]) + b_se[:, None, None, :]

    def wino2x2_conv(x, cp, use_int8):
        # Unrolled Winograd F(2x2, 3x3) butterfly: zero dense 4x4 transform matmuls.
        b_sz = x.shape[0]
        c_in = x.shape[3]
        xp = jnp.pad(x.astype(jnp.float32), ((0, 0), (1, 1), (1, 1), (0, 0)))

        r0 = xp[:, 0:8:2, :, :]
        r1 = xp[:, 1:9:2, :, :]
        r2 = xp[:, 2:10:2, :, :]
        r3 = xp[:, 3:11:2, :, :]

        t_rows = (r0 - r2, r1 + r2, r2 - r1, r1 - r3)
        v_list = []
        for tr in t_rows:
            c0 = tr[:, :, 0:8:2, :]
            c1 = tr[:, :, 1:9:2, :]
            c2 = tr[:, :, 2:10:2, :]
            c3 = tr[:, :, 3:11:2, :]
            v_list.append((c0 - c2).reshape(b_sz * 16, c_in))
            v_list.append((c1 + c2).reshape(b_sz * 16, c_in))
            v_list.append((c2 - c1).reshape(b_sz * 16, c_in))
            v_list.append((c1 - c3).reshape(b_sz * 16, c_in))
        v = jnp.stack(v_list, axis=0)  # (16, b*16, C_in)

        if use_int8:
            sa = jnp.maximum(jnp.max(jnp.abs(v), axis=-1, keepdims=True), 1e-8) / 127.0
            vq = jnp.clip(jnp.round(v / sa), -127.0, 127.0).astype(jnp.int8)
            m_q = lax.dot_general(
                vq,
                cp["uq"],
                dimension_numbers=(((2,), (1,)), ((0,), (0,))),
                preferred_element_type=jnp.int32,
            )
            m = m_q.astype(jnp.float32) * (sa * cp["sw"])
        else:
            m = lax.dot_general(
                v.astype(dtype),
                cp["u"],
                dimension_numbers=(((2,), (1,)), ((0,), (0,))),
                preferred_element_type=jnp.float32,
            )

        c_out = m.shape[2]
        m = m.reshape(4, 4, b_sz, 4, 4, c_out)
        s0 = m[0] + m[1] + m[2]
        s1 = m[1] - m[2] - m[3]
        y00 = s0[0] + s0[1] + s0[2]
        y01 = s0[1] - s0[2] - s0[3]
        y10 = s1[0] + s1[1] + s1[2]
        y11 = s1[1] - s1[2] - s1[3]
        row_even = jnp.stack((y00, y01), axis=3).reshape(b_sz, 4, 8, c_out)
        row_odd = jnp.stack((y10, y11), axis=3).reshape(b_sz, 4, 8, c_out)
        y = jnp.stack((row_even, row_odd), axis=2).reshape(b_sz, 8, 8, c_out)
        return y.astype(dtype) + cp["b"]

    def int8_direct_conv(rq, cp):
        y_q = lax.conv_general_dilated(
            rq,
            cp["wq"],
            window_strides=(1, 1),
            padding="SAME",
            dimension_numbers=("NHWC", "HWIO", "NHWC"),
            preferred_element_type=jnp.int32,
        )
        return (y_q.astype(jnp.float32) * cp["sw_fused"] + cp["b_eff"]).astype(dtype)

    def tower_conv(x, cp):
        if mode == "bf16":
            y = lax.conv_general_dilated(
                x,
                cp["w"],
                window_strides=(1, 1),
                padding="SAME",
                dimension_numbers=("NHWC", "HWIO", "NHWC"),
            )
            return y + cp["b"]
        if mode == "winograd":
            return wino2x2_conv(x, cp, use_int8=False)
        return wino2x2_conv(x, cp, use_int8=True)

    def _forward_chunk(x_c, ids_c=None):
        x_nhwc = unpack_packed_to_nhwc_jax(x_c) if x_c.ndim == 2 else x_c
        x = x_nhwc.astype(dtype)
        # INPUT_SCALE is already folded into stem.w.
        h = (
            lax.conv_general_dilated(
                x,
                infer_params["stem"]["w"],
                window_strides=(1, 1),
                padding="SAME",
                dimension_numbers=("NHWC", "HWIO", "NHWC"),
            )
            + infer_params["stem"]["b"]
        )
        for blk in infer_params["tower"]:
            if mode == "int8":
                r = int8_direct_conv(rmsnorm_relu_int8(h, blk["norm1"]), blk["conv1"])
                r = int8_direct_conv(rmsnorm_relu_int8(r, blk["norm2"]), blk["conv2"])
            else:
                r = jax.nn.relu(rmsnorm(h, blk["norm1"]))
                r = tower_conv(r, blk["conv1"])
                r = jax.nn.relu(rmsnorm(r, blk["norm2"]))
                r = tower_conv(r, blk["conv2"])
            r = se_block(r, blk["se"])
            h = h + r
        h = jax.nn.relu(rmsnorm(h, infer_params["final_norm"]))

        b_sz = h.shape[0]
        c_dim = h.shape[3]
        fused = h.reshape(b_sz, 64, c_dim) @ infer_params["heads"]["w"] + infer_params["heads"]["b"]
        qk_flat, pf_flat, pt_flat, vc_flat = jnp.split(
            fused, (2 * key_size, 2 * key_size + 4, 2 * key_size + 8), axis=-1
        )
        q, k = jnp.split(qk_flat.astype(dtype), 2, axis=-1)
        logits_4096 = jnp.matmul(
            q, jnp.swapaxes(k, -1, -2), preferred_element_type=jnp.float32
        ).reshape(b_sz, 4096)
        logits_t = jnp.transpose(logits_4096, (1, 0))
        pairs_t = jnp.take(logits_t, pair_idx, axis=0) * scale

        pf_nhwc = pf_flat.reshape(b_sz, 8, 8, 4).astype(jnp.float32)
        pt_nhwc = pt_flat.reshape(b_sz, 8, 8, 4).astype(jnp.float32)
        pf_t = jnp.transpose(pf_nhwc, (3, 1, 2, 0)).reshape(256, b_sz)
        pt_t = jnp.transpose(pt_nhwc, (3, 1, 2, 0)).reshape(256, b_sz)
        promo_off_t = jnp.take(pf_t, promo_from_idx, axis=0) + jnp.take(pt_t, promo_to_idx, axis=0)
        policy_t = jnp.concatenate((pairs_t[:-88], pairs_t[-88:] + promo_off_t), axis=0)

        vh_nhwc = jax.nn.relu(rmsnorm(vc_flat.reshape(b_sz, 8, 8, 8), infer_params["val_norm"]))
        vh = jnp.transpose(vh_nhwc, (0, 3, 1, 2)).reshape(b_sz, 512)
        vh = jax.nn.relu(vh @ infer_params["val_fc1"]["w"] + infer_params["val_fc1"]["b"])
        wdl = (vh @ infer_params["val_fc2"]["w"] + infer_params["val_fc2"]["b"]).astype(jnp.float32)

        if ids_c is None:
            return jnp.transpose(policy_t, (1, 0)), wdl

        ids_i32 = ids_c.astype(jnp.int32)
        clamped = jnp.minimum(ids_i32, N_ACTIONS - 1)
        # TPU major-axis gather directly on policy_t (1880, B) avoids extra transpose.
        gathered = jnp.take_along_axis(policy_t, jnp.transpose(clamped, (1, 0)), axis=0)
        gathered = jnp.transpose(gathered, (1, 0))
        masked = jnp.where(ids_i32 == N_ACTIONS, -1e9, gathered)
        probs = jax.nn.softmax(masked, axis=1)
        wdl_p = jax.nn.softmax(wdl, axis=1)
        value = (wdl_p[:, 0] - wdl_p[:, 2])[:, None]
        return jnp.concatenate((probs, value), axis=1)

    total_b = int(x_in.shape[0])
    if (
        mode in ("winograd", "winograd-int8")
        and chunk_size > 0
        and total_b >= 2 * chunk_size
        and total_b % chunk_size == 0
    ):
        n_chunks = total_b // chunk_size
        x_chunks = x_in.reshape((n_chunks, chunk_size) + x_in.shape[1:])
        if legal_ids is None:

            def scan_fn(_, xc):
                return None, _forward_chunk(xc, None)

            _, (pol_c, wdl_c) = lax.scan(scan_fn, None, x_chunks)
            return pol_c.reshape((total_b,) + pol_c.shape[2:]), wdl_c.reshape(
                (total_b,) + wdl_c.shape[2:]
            )

        id_chunks = legal_ids.reshape((n_chunks, chunk_size) + legal_ids.shape[1:])

        def scan_fn_ids(_, pair):
            xc, ic = pair
            return None, _forward_chunk(xc, ic)

        _, out_c = lax.scan(scan_fn_ids, None, (x_chunks, id_chunks))
        return out_c.reshape((total_b,) + out_c.shape[2:])

    return _forward_chunk(x_in, legal_ids)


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

    return torch.from_numpy(np.array(arr, dtype=np.float32, copy=True))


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
