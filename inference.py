# file: inference.py
"""Fast CPU/CUDA inference engines (Winograd F(4x4,3x3) + fused Fortran V2) and MCTS helpers."""

from contextlib import contextmanager
from time import perf_counter

import numpy as np
import torch

from encoding import MAX_LEGAL, N_ACTIONS, STATE_BYTES, encode, move_ids
from hardware import amp
from network import legal_logits
from search import Node, key, terminal_value

# Winograd F(4x4, 3x3) filter transform matrix G (points: 0, 1, -1, 2, -2, inf)
_WINO_G = np.array(
    [
        [1.0 / 4.0, 0.0, 0.0],
        [-1.0 / 6.0, -1.0 / 6.0, -1.0 / 6.0],
        [-1.0 / 6.0, 1.0 / 6.0, -1.0 / 6.0],
        [1.0 / 24.0, 1.0 / 12.0, 1.0 / 6.0],
        [1.0 / 24.0, -1.0 / 12.0, 1.0 / 6.0],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float32,
)

_INPUT_SCALE_52 = np.array(
    [1.0] * 40 + [1.0 / 8.0] * 6 + [1.0 / 100.0] + [1.0 / 8.0] * 5,
    dtype=np.float32,
)

_V2_REQUIRED_SYMS = (
    "f_v2_unpack_and_wino_stem",
    "f_v2_stem_epilogue",
    "f_v2_mid_block",
    "f_v2_end_block",
    "f_v2_heads_legal",
    "f_v2_heads_full",
)

_UCI_REQUIRED_SYMS = (
    "f_uci_create",
    "f_uci_destroy",
    "f_uci_new_game",
    "f_uci_set_position",
    "f_uci_position_info",
    "f_uci_collect_batch",
    "f_uci_accept_batch",
    "f_uci_best_move",
    "f_uci_root_stats",
)


def _get_fortran_v2_lib():
    try:
        from selfplay import fortran_available, load_fortran_lib

        if not fortran_available():
            return None
        lib = load_fortran_lib()
        if all(hasattr(lib, sym) for sym in _V2_REQUIRED_SYMS):
            return lib
    except OSError:
        return None
    return None


def fortran_uci_available():
    try:
        from selfplay import fortran_available, load_fortran_lib

        if not fortran_available():
            return False
        lib = load_fortran_lib()
        return all(hasattr(lib, sym) for sym in _UCI_REQUIRED_SYMS)
    except OSError:
        return False


def _wino_transform_weight(w_np):
    """Transform (Cout, Cin, 3, 3) float32 conv weights into (36, Cin, Cout) contiguous torch tensor."""
    w = np.ascontiguousarray(w_np, dtype=np.float32)
    # G @ w @ G^T over the 3x3 kernel dimensions -> (Cout, Cin, 6, 6)
    u = _WINO_G @ (w @ _WINO_G.T)
    u = np.ascontiguousarray(np.transpose(u, (2, 3, 1, 0)).reshape(36, w.shape[1], w.shape[0]))
    return torch.from_numpy(u)


def _sd_np(sd, name):
    return np.ascontiguousarray(sd[name].detach().cpu().float().numpy(), dtype=np.float32)


def _fold_conv_bn_inplace(conv, bn):
    """Fold BatchNorm2d into preceding Conv2d for faster v1 CPU inference."""
    with torch.no_grad():
        scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        conv.weight.mul_(scale.view(-1, 1, 1, 1))
        if conv.bias is None:
            conv.bias = torch.nn.Parameter(torch.zeros(conv.out_channels, dtype=conv.weight.dtype))
        conv.bias.sub_(bn.running_mean).mul_(scale).add_(bn.bias)


def optimize_v1_for_cpu(net):
    """Fold BatchNorm layers into Conv2d inside ChessNet (v1) in place."""
    if hasattr(net, "stem") and len(net.stem) >= 2:
        if isinstance(net.stem[0], torch.nn.Conv2d) and isinstance(net.stem[1], torch.nn.BatchNorm2d):
            _fold_conv_bn_inplace(net.stem[0], net.stem[1])
            net.stem[1] = torch.nn.Identity()
    if hasattr(net, "tower"):
        for blk in net.tower:
            p = blk.path
            if len(p) >= 5:
                _fold_conv_bn_inplace(p[0], p[1])
                p[1] = torch.nn.Identity()
                _fold_conv_bn_inplace(p[3], p[4])
                p[4] = torch.nn.Identity()
    if hasattr(net, "value") and len(net.value) >= 2:
        if isinstance(net.value[0], torch.nn.Conv2d) and isinstance(net.value[1], torch.nn.BatchNorm2d):
            _fold_conv_bn_inplace(net.value[0], net.value[1])
            net.value[1] = torch.nn.Identity()
    return net


class V2WinogradEngine:
    """Fused Winograd F(4x4, 3x3) + Fortran OpenMP inference engine for ChessNetV2 on CPU.

    Discards unused training-only auxiliary heads (soft_*, mlh_fc) and folds input_scale
    into the stem weights. Uses flat pre-allocated reusable buffers for zero-allocation
    forward passes across variable batch sizes.
    """

    def __init__(self, state_dict, n_threads=4, init_cap=32, lib=None):
        self.lib = lib if lib is not None else _get_fortran_v2_lib()
        if self.lib is None:
            raise RuntimeError("libbb_chess.so is missing V2 inference symbols; run ./build.sh")

        self.n_threads = max(1, int(n_threads))
        stem_w = _sd_np(state_dict, "stem.weight")
        width = int(stem_w.shape[0])
        self.width = width

        block_ids = sorted(
            int(k.split(".")[1])
            for k in state_dict
            if k.startswith("tower.") and k.endswith(".conv1.weight")
        )
        if block_ids != list(range(len(block_ids))):
            raise ValueError(f"non-contiguous tower block indices: {block_ids}")
        self.blocks = len(block_ids)

        qk_w = _sd_np(state_dict, "qk.weight")
        self.key_size = int(qk_w.shape[0]) // 2
        self.d_heads = 2 * self.key_size + 16

        # Fold input_scale[:52] directly into stem weights and ignore zero-padded channels 52..63.
        stem_w_52 = stem_w[:, :52, :, :] * _INPUT_SCALE_52.reshape(1, 52, 1, 1)
        self.U_stem = _wino_transform_weight(stem_w_52)
        self.stem_b = _sd_np(state_dict, "stem.bias")
        self.stem_b_ptr = self.stem_b.ctypes.data

        final_gamma = _sd_np(state_dict, "final_norm.gamma").reshape(-1)
        final_beta = _sd_np(state_dict, "final_norm.beta").reshape(-1)

        if self.blocks > 0:
            self.gamma1_first = _sd_np(state_dict, "tower.0.norm1.gamma").reshape(-1)
            self.beta1_first = _sd_np(state_dict, "tower.0.norm1.beta").reshape(-1)
            self.se_channels = int(_sd_np(state_dict, "tower.0.se.fc1.weight").shape[0])
        else:
            self.gamma1_first = final_gamma
            self.beta1_first = final_beta
            self.se_channels = 0
        self.gamma1_first_ptr = self.gamma1_first.ctypes.data
        self.beta1_first_ptr = self.beta1_first.ctypes.data

        # Pre-pack all residual block weights & keep raw ctypes pointers for minimal dispatch overhead.
        self._block_arrays = []
        self._block_specs = []
        for i in range(self.blocks):
            pfx = f"tower.{i}"
            U1 = _wino_transform_weight(_sd_np(state_dict, f"{pfx}.conv1.weight"))
            b1 = _sd_np(state_dict, f"{pfx}.conv1.bias")
            g2 = _sd_np(state_dict, f"{pfx}.norm2.gamma").reshape(-1)
            be2 = _sd_np(state_dict, f"{pfx}.norm2.beta").reshape(-1)
            U2 = _wino_transform_weight(_sd_np(state_dict, f"{pfx}.conv2.weight"))
            b2 = _sd_np(state_dict, f"{pfx}.conv2.bias")
            # PyTorch fc1.weight is (se_C, 2*C) row-major -> Fortran col-major (2*C, se_C) directly.
            fc1_w = _sd_np(state_dict, f"{pfx}.se.fc1.weight")
            fc1_b = _sd_np(state_dict, f"{pfx}.se.fc1.bias")
            # Transpose fc2.weight so Fortran col-major is (2*C, se_C) for stride-1 SIMD accumulation.
            fc2_w = np.ascontiguousarray(_sd_np(state_dict, f"{pfx}.se.fc2.weight").T)
            fc2_b = _sd_np(state_dict, f"{pfx}.se.fc2.bias")
            if i + 1 < self.blocks:
                ng = _sd_np(state_dict, f"tower.{i + 1}.norm1.gamma").reshape(-1)
                nb = _sd_np(state_dict, f"tower.{i + 1}.norm1.beta").reshape(-1)
                is_last = 0
            else:
                ng = final_gamma
                nb = final_beta
                is_last = 1
            self._block_arrays.append((b1, g2, be2, b2, fc1_w, fc1_b, fc2_w, fc2_b, ng, nb))
            self._block_specs.append(
                (
                    U1,
                    b1.ctypes.data,
                    g2.ctypes.data,
                    be2.ctypes.data,
                    U2,
                    b2.ctypes.data,
                    fc1_w.ctypes.data,
                    fc1_b.ctypes.data,
                    fc2_w.ctypes.data,
                    fc2_b.ctypes.data,
                    ng.ctypes.data,
                    nb.ctypes.data,
                    is_last,
                )
            )

        # Combined 1x1 head projection: [qk | promo_from | promo_to | val_conv]
        pf_w = _sd_np(state_dict, "promo_from.weight")
        pt_w = _sd_np(state_dict, "promo_to.weight")
        vc_w = _sd_np(state_dict, "val_conv.weight")
        w_heads_np = np.concatenate(
            [
                qk_w.reshape(2 * self.key_size, width).T,
                pf_w.reshape(4, width).T,
                pt_w.reshape(4, width).T,
                vc_w.reshape(8, width).T,
            ],
            axis=1,
        )
        self.W_heads = torch.from_numpy(np.ascontiguousarray(w_heads_np, dtype=np.float32))
        self.b_heads = np.ascontiguousarray(
            np.concatenate(
                [
                    _sd_np(state_dict, "qk.bias"),
                    _sd_np(state_dict, "promo_from.bias"),
                    _sd_np(state_dict, "promo_to.bias"),
                    np.zeros(8, dtype=np.float32),
                ]
            ),
            dtype=np.float32,
        )
        self.b_heads_ptr = self.b_heads.ctypes.data

        self.val_gamma = _sd_np(state_dict, "val_norm.gamma").reshape(-1)
        self.val_beta = _sd_np(state_dict, "val_norm.beta").reshape(-1)
        # Permute val_fc1.weight from NCHW (128, 8, 64) to NHWC (128, 64, 8) -> (128, 512) row-major
        # which Fortran reads directly as column-major (512, 128).
        vfc1_w = _sd_np(state_dict, "val_fc1.weight").reshape(128, 8, 64).transpose(0, 2, 1)
        self.val_fc1_w = np.ascontiguousarray(vfc1_w.reshape(128, 512), dtype=np.float32)
        self.val_fc1_b = _sd_np(state_dict, "val_fc1.bias")
        self.val_fc2_w = _sd_np(state_dict, "val_fc2.weight")
        self.val_fc2_b = _sd_np(state_dict, "val_fc2.bias")

        self.val_gamma_ptr = self.val_gamma.ctypes.data
        self.val_beta_ptr = self.val_beta.ctypes.data
        self.val_fc1_w_ptr = self.val_fc1_w.ctypes.data
        self.val_fc1_b_ptr = self.val_fc1_b.ctypes.data
        self.val_fc2_w_ptr = self.val_fc2_w.ctypes.data
        self.val_fc2_b_ptr = self.val_fc2_b.ctypes.data

        # Pre-allocate reusable flat 1D scratch buffers (guaranteed contiguous slices).
        self._cap = 0
        self._ensure_cap(max(1, int(init_cap)))

    def _ensure_cap(self, b):
        if b <= self._cap:
            return
        cap = max(b, self._cap * 2 if self._cap else 32)
        w = self.width
        self._V_stem_flat = torch.empty(36 * 4 * cap * 52, dtype=torch.float32)
        self._V_flat = torch.empty(36 * 4 * cap * w, dtype=torch.float32)
        self._M_flat = torch.empty(36 * 4 * cap * w, dtype=torch.float32)
        self._H_flat = torch.empty(cap * 64 * w, dtype=torch.float32)
        self._HEADS_flat = torch.empty(cap * 64 * self.d_heads, dtype=torch.float32)
        self._cap = cap

    def set_num_threads(self, n):
        self.n_threads = max(1, int(n))

    def _run_trunk_and_head_proj(self, packed_u8, b):
        self._ensure_cap(b)
        w = self.width
        nt = self.n_threads
        lib = self.lib

        v_stem = self._V_stem_flat[: 36 * 4 * b * 52].view(36, 4 * b, 52)
        v_buf = self._V_flat[: 36 * 4 * b * w].view(36, 4 * b, w)
        m_buf = self._M_flat[: 36 * 4 * b * w].view(36, 4 * b, w)
        h_buf = self._H_flat[: b * 64 * w].view(b * 64, w)
        heads_buf = self._HEADS_flat[: b * 64 * self.d_heads].view(b * 64, self.d_heads)

        v_stem_ptr = v_stem.data_ptr()
        v_ptr = v_buf.data_ptr()
        m_ptr = m_buf.data_ptr()
        h_ptr = h_buf.data_ptr()

        lib.f_v2_unpack_and_wino_stem(b, packed_u8.ctypes.data, v_stem_ptr, nt)
        torch.bmm(v_stem, self.U_stem, out=m_buf)
        lib.f_v2_stem_epilogue(
            b,
            w,
            m_ptr,
            self.stem_b_ptr,
            self.gamma1_first_ptr,
            self.beta1_first_ptr,
            1 if self.blocks > 0 else 0,
            h_ptr,
            v_ptr,
            nt,
        )

        mid_fn = lib.f_v2_mid_block
        end_fn = lib.f_v2_end_block
        se_c = self.se_channels
        bmm = torch.bmm
        for (
            U1,
            b1_ptr,
            g2_ptr,
            be2_ptr,
            U2,
            b2_ptr,
            fc1_w_ptr,
            fc1_b_ptr,
            fc2_w_ptr,
            fc2_b_ptr,
            ng_ptr,
            nb_ptr,
            is_last,
        ) in self._block_specs:
            bmm(v_buf, U1, out=m_buf)
            mid_fn(b, w, m_ptr, b1_ptr, g2_ptr, be2_ptr, v_ptr, nt)
            bmm(v_buf, U2, out=m_buf)
            end_fn(
                b,
                w,
                se_c,
                m_ptr,
                b2_ptr,
                fc1_w_ptr,
                fc1_b_ptr,
                fc2_w_ptr,
                fc2_b_ptr,
                ng_ptr,
                nb_ptr,
                is_last,
                h_ptr,
                v_ptr,
                nt,
            )

        torch.mm(h_buf, self.W_heads, out=heads_buf)
        return heads_buf

    def eval_packed_legal(self, packed_u8, ids_u16, nm_i32, count, priors_out, values_out):
        """Zero-allocation forward pass returning normalized legal priors and W-L values."""
        if count <= 0:
            return
        max_nm = int(priors_out.shape[1])
        with torch.inference_mode():
            heads_buf = self._run_trunk_and_head_proj(packed_u8, count)
            self.lib.f_v2_heads_legal(
                count,
                self.key_size,
                heads_buf.data_ptr(),
                self.b_heads_ptr,
                self.val_gamma_ptr,
                self.val_beta_ptr,
                self.val_fc1_w_ptr,
                self.val_fc1_b_ptr,
                self.val_fc2_w_ptr,
                self.val_fc2_b_ptr,
                ids_u16.ctypes.data,
                nm_i32.ctypes.data,
                max_nm,
                priors_out.ctypes.data,
                values_out.ctypes.data,
                self.n_threads,
            )

    def forward_raw(self, packed_u8):
        """Full 1880-action policy logits and 3 WDL logits for exact parity verification."""
        arr = np.ascontiguousarray(packed_u8, dtype=np.uint8)
        b = int(arr.shape[0])
        policy = np.empty((b, N_ACTIONS), dtype=np.float32)
        wdl = np.empty((b, 3), dtype=np.float32)
        if b == 0:
            return policy, wdl
        with torch.inference_mode():
            heads_buf = self._run_trunk_and_head_proj(arr, b)
            self.lib.f_v2_heads_full(
                b,
                self.key_size,
                heads_buf.data_ptr(),
                self.b_heads_ptr,
                self.val_gamma_ptr,
                self.val_beta_ptr,
                self.val_fc1_w_ptr,
                self.val_fc1_b_ptr,
                self.val_fc2_w_ptr,
                self.val_fc2_b_ptr,
                policy.ctypes.data,
                wdl.ctypes.data,
                self.n_threads,
            )
        return policy, wdl


class Predictor:
    """Unified predictor supporting fused Fortran Winograd V2 (CPU) and PyTorch (v1/CUDA)."""

    def __init__(self, net, device, dtype, v2_engine=None, threads=1):
        self.net = net
        self.device = device
        self.dtype = dtype
        self.v2_engine = v2_engine
        self.threads = max(1, int(threads))
        self.seconds = 0.0
        self.batches = 0
        self.positions = 0
        self.forward_seconds = 0.0
        self._buf_cap = 0
        self._packed_buf = None
        self._ids_buf = None
        self._nm_buf = None
        self._priors_buf = None
        self._values_buf = None

    @classmethod
    def from_checkpoint(cls, checkpoint_path, device_name="cpu", threads=4, use_fortran_v2=True):
        from hardware import configure_device
        from network import load_model_from_checkpoint

        torch.set_num_threads(threads)
        device, dtype = configure_device(device_name, "auto")
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        fmt = state.get("format", 1)
        if fmt not in (1, 2):
            raise ValueError(f"expected a format-1 or format-2 checkpoint, got {fmt}")

        cfg = state.get("config", {})
        arch_override = state.get("architecture")
        if fmt == 2:
            arch = "v2"
        else:
            arch = (
                arch_override.get("arch")
                if isinstance(arch_override, dict) and "arch" in arch_override
                else cfg.get("arch", "v1")
            )

        if arch == "v2" and device.type == "cpu" and use_fortran_v2:
            lib = _get_fortran_v2_lib()
            if lib is not None:
                engine = V2WinogradEngine(state["model"], n_threads=threads, init_cap=32, lib=lib)
                return cls(None, device, torch.float32, v2_engine=engine, threads=threads)

        net, _cfg, loaded_arch = load_model_from_checkpoint(state, device=None)
        net.eval()
        if loaded_arch == "v1" and device.type == "cpu":
            optimize_v1_for_cpu(net)
        net = net.to(device, memory_format=torch.channels_last)
        return cls(net, device, dtype, v2_engine=None, threads=threads)

    def set_num_threads(self, n):
        self.threads = max(1, int(n))
        torch.set_num_threads(self.threads)
        if self.v2_engine is not None:
            self.v2_engine.set_num_threads(self.threads)

    def _ensure_req_bufs(self, n):
        if n <= self._buf_cap:
            return
        cap = max(n, self._buf_cap * 2 if self._buf_cap else 32)
        self._packed_buf = np.empty((cap, STATE_BYTES), dtype=np.uint8)
        self._ids_buf = np.empty((cap, MAX_LEGAL), dtype=np.uint16)
        self._nm_buf = np.empty(cap, dtype=np.int32)
        self._priors_buf = np.empty((cap, MAX_LEGAL), dtype=np.float32)
        self._values_buf = np.empty(cap, dtype=np.float32)
        self._buf_cap = cap

    def eval_packed_batch(self, packed_u8, ids_u16, nm_i32, count, priors_out, values_out):
        """Evaluate a pre-packed batch directly into caller-owned contiguous NumPy arrays."""
        start = perf_counter()
        if self.v2_engine is not None:
            t0 = perf_counter()
            self.v2_engine.eval_packed_legal(packed_u8, ids_u16, nm_i32, count, priors_out, values_out)
            self.forward_seconds += perf_counter() - t0
            if not (np.isfinite(values_out[:count]).all() and np.isfinite(priors_out[:count, : int(nm_i32[:count].max())]).all()):
                raise ValueError("network produced non-finite policy or value")
        else:
            max_nm = int(nm_i32[:count].max())
            ids_i64 = np.full((count, max_nm), N_ACTIONS, dtype=np.int64)
            for i in range(count):
                k = int(nm_i32[i])
                ids_i64[i, :k] = ids_u16[i, :k]
            with torch.inference_mode(), amp(self.device, self.dtype):
                x = torch.from_numpy(packed_u8[:count]).to(self.device)
                t0 = perf_counter()
                policy, value = self.net(x)
                self.forward_seconds += perf_counter() - t0
                priors = legal_logits(policy, torch.from_numpy(ids_i64).to(self.device)).softmax(1)
                wdl = value.float().softmax(1)
                out = torch.cat((priors, wdl[:, :1] - wdl[:, 2:3]), dim=1).cpu().numpy()
            if not np.isfinite(out).all():
                raise ValueError("network produced non-finite policy or value")
            priors_out[:count, :max_nm] = out[:, :max_nm]
            values_out[:count] = out[:, -1]

        self.seconds += perf_counter() - start
        self.batches += 1
        self.positions += count

    def __call__(self, requests):
        n = len(requests)
        if n == 0:
            return []
        if self.v2_engine is not None:
            start = perf_counter()
            self._ensure_req_bufs(n)
            for i, (state, actions) in enumerate(requests):
                self._packed_buf[i] = np.frombuffer(state, dtype=np.uint8)
                k = len(actions)
                self._nm_buf[i] = k
                self._ids_buf[i, :k] = actions
            t0 = perf_counter()
            self.v2_engine.eval_packed_legal(
                self._packed_buf, self._ids_buf, self._nm_buf, n, self._priors_buf, self._values_buf
            )
            self.forward_seconds += perf_counter() - t0
            self.seconds += perf_counter() - start
            self.batches += 1
            self.positions += n
            vals = self._values_buf[:n]
            if not np.isfinite(vals).all():
                raise ValueError("network produced non-finite value")
            results = []
            for i in range(n):
                k = int(self._nm_buf[i])
                p = self._priors_buf[i, :k].copy()
                if not np.isfinite(p).all():
                    raise ValueError("network produced non-finite policy")
                results.append((p, float(vals[i])))
            return results

        start = perf_counter()
        states = bytearray().join(x for x, _ in requests)
        ids = np.full((n, max(len(a) for _, a in requests)), N_ACTIONS, dtype=np.int64)
        for i, (_, actions) in enumerate(requests):
            ids[i, : len(actions)] = actions
        with torch.inference_mode(), amp(self.device, self.dtype):
            x = torch.frombuffer(states, dtype=torch.uint8).reshape(-1, STATE_BYTES).to(self.device)
            t0 = perf_counter()
            policy, value = self.net(x)
            self.forward_seconds += perf_counter() - t0
            priors = legal_logits(policy, torch.from_numpy(ids).to(self.device)).softmax(1)
            wdl = value.float().softmax(1)
            out = torch.cat((priors, wdl[:, :1] - wdl[:, 2:3]), dim=1).cpu().numpy()
        self.seconds += perf_counter() - start
        self.batches += 1
        self.positions += n
        if not np.isfinite(out).all():
            raise ValueError("network produced non-finite policy or value")
        return [(row[: len(actions)], float(row[-1])) for row, (_, actions) in zip(out, requests)]

    def timing(self):
        return {
            "seconds": self.seconds,
            "positions": self.positions,
            "batches": self.batches,
            "ms_per_position": 1000 * self.seconds / self.positions if self.positions else None,
            "mean_batch_size": self.positions / self.batches if self.batches else None,
        }


class FortranUCISearch:
    """Single-tree competitive MCTS engine backed by compiled Fortran (libbb_chess.so)."""

    MAX_BATCH = 512
    MAX_PV_BYTES = 160

    def __init__(self, max_batch=MAX_BATCH):
        import ctypes
        from selfplay import load_fortran_lib

        self._ctypes = ctypes
        self._lib = load_fortran_lib()
        for sym in _UCI_REQUIRED_SYMS:
            if not hasattr(self._lib, sym):
                raise RuntimeError(f"libbb_chess.so is missing {sym}; rebuild with ./build.sh")
        self._ctx = self._lib.f_uci_create()
        self._max_batch = min(self.MAX_BATCH, max(1, int(max_batch)))

        self._states = np.empty((self._max_batch, STATE_BYTES), dtype=np.uint8)
        self._ids = np.empty((self._max_batch, MAX_LEGAL), dtype=np.uint16)
        self._nm = np.empty(self._max_batch, dtype=np.int32)
        self._priors = np.empty((self._max_batch, MAX_LEGAL), dtype=np.float32)
        self._values = np.empty(self._max_batch, dtype=np.float32)

        # Reusable ctypes out-parameters
        self._c_ab = ctypes.c_int32()
        self._c_term = ctypes.c_int32()
        self._c_deep = ctypes.c_int32()
        self._c_mate = ctypes.c_int32()
        self._c_done = ctypes.c_int32()
        self._c_turn = ctypes.c_int32()
        self._c_nleg = ctypes.c_int32()
        self._c_flen = ctypes.c_int32()
        self._c_rtot = ctypes.c_int32()
        self._c_bn = ctypes.c_int32()
        self._c_bq = ctypes.c_float()
        self._c_pvlen = ctypes.c_int32()
        self._c_uci_buf = ctypes.create_string_buffer(8)
        self._c_pv_buf = ctypes.create_string_buffer(self.MAX_PV_BYTES)

        self._rs_ucis = np.empty((MAX_LEGAL, 8), dtype=np.uint8)
        self._rs_visits = np.empty(MAX_LEGAL, dtype=np.int32)
        self._rs_priors = np.empty(MAX_LEGAL, dtype=np.float32)
        self._rs_qs = np.empty(MAX_LEGAL, dtype=np.float32)
        self._c_rs_n = ctypes.c_int32()
        self._c_rs_rtot = ctypes.c_int32()
        self._c_rs_mate = ctypes.c_int32()

    def new_game(self):
        self._lib.f_uci_new_game(self._ctx)

    def set_position(self, fen_str, moves_uci):
        b_fen = fen_str.encode("ascii") if fen_str else b"startpos"
        n_moves = len(moves_uci)
        if n_moves > 0:
            packed_moves = b"".join(m.encode("ascii").ljust(8, b" ")[:8] for m in moves_uci)
        else:
            packed_moves = b""
        err = self._lib.f_uci_set_position(
            self._ctx, b_fen, len(b_fen), packed_moves if n_moves else None, n_moves
        )
        if err != 0:
            raise ValueError("invalid FEN or illegal move in position history")

    def position_info(self):
        ctypes = self._ctypes
        self._lib.f_uci_position_info(
            self._ctx,
            ctypes.byref(self._c_turn),
            ctypes.byref(self._c_nleg),
            self._c_uci_buf,
            ctypes.byref(self._c_flen),
            ctypes.byref(self._c_rtot),
        )
        first_uci = self._c_uci_buf.raw[: self._c_flen.value].decode("ascii")
        # Return (is_white, n_legal, first_uci, root_total)
        return self._c_turn.value == 0, self._c_nleg.value, first_uci, self._c_rtot.value

    def step_batch(self, predictor, max_batch, remaining_node_limit=-1):
        """Run one collect -> eval -> accept MCTS batch.

        Returns (added_nodes, nn_evals, deepest, mate_found, done).
        """
        ctypes = self._ctypes
        mb = min(self._max_batch, max(1, int(max_batch)))
        self._lib.f_uci_collect_batch(
            self._ctx,
            mb,
            int(remaining_node_limit),
            self._states.ctypes.data,
            self._ids.ctypes.data,
            self._nm.ctypes.data,
            ctypes.byref(self._c_ab),
            ctypes.byref(self._c_term),
            ctypes.byref(self._c_deep),
            ctypes.byref(self._c_mate),
            ctypes.byref(self._c_done),
        )
        ab = self._c_ab.value
        tb = self._c_term.value
        deep = self._c_deep.value
        mate = self._c_mate.value != 0
        done = self._c_done.value != 0
        if ab > 0:
            predictor.eval_packed_batch(
                self._states, self._ids, self._nm, ab, self._priors, self._values
            )
            self._lib.f_uci_accept_batch(
                self._ctx,
                MAX_LEGAL,
                ab,
                self._priors.ctypes.data,
                self._values.ctypes.data,
            )
        return ab + tb, ab, deep, mate, done

    def best_move(self):
        ctypes = self._ctypes
        self._lib.f_uci_best_move(
            self._ctx,
            self._c_uci_buf,
            ctypes.byref(self._c_flen),
            ctypes.byref(self._c_rtot),
            ctypes.byref(self._c_bn),
            ctypes.byref(self._c_bq),
            self._c_pv_buf,
            ctypes.byref(self._c_pvlen),
        )
        uci = self._c_uci_buf.raw[: self._c_flen.value].decode("ascii")
        pv = self._c_pv_buf.raw[: self._c_pvlen.value].decode("ascii")
        return uci, self._c_rtot.value, self._c_bn.value, float(self._c_bq.value), pv

    def root_stats(self):
        ctypes = self._ctypes
        self._lib.f_uci_root_stats(
            self._ctx,
            MAX_LEGAL,
            ctypes.byref(self._c_rs_n),
            self._rs_ucis.ctypes.data,
            self._rs_visits.ctypes.data,
            self._rs_priors.ctypes.data,
            self._rs_qs.ctypes.data,
            ctypes.byref(self._c_rs_rtot),
            ctypes.byref(self._c_rs_mate),
        )
        n = int(self._c_rs_n.value)
        rtot = int(self._c_rs_rtot.value)
        mate_idx = int(self._c_rs_mate.value)
        entries = []
        for i in range(n):
            uci = self._rs_ucis[i].tobytes().decode("ascii").strip()
            vis = int(self._rs_visits[i])
            prior = float(self._rs_priors[i])
            raw_q = float(self._rs_qs[i])
            if mate_idx >= 0:
                p = 1.0 if i == mate_idx else 0.0
                q_val = 1.0 if i == mate_idx else (round(raw_q, 5) if vis > 0 else None)
            else:
                if rtot > 0:
                    p = vis / rtot
                elif n == 1:
                    p = 1.0
                else:
                    p = prior
                q_val = round(raw_q, 5) if vis > 0 else None
            sort_key = (
                0 if i == mate_idx else 1,
                -vis,
                -(raw_q if vis > 0 else -2.0),
                -prior,
            )
            entries.append((
                sort_key,
                {
                    "uci": uci,
                    "n": vis,
                    "p": round(p, 6),
                    "prior": round(prior, 6),
                    "q": q_val,
                },
            ))
        entries.sort(key=lambda item: item[0])
        return {
            "total": rtot,
            "mate": mate_idx >= 0,
            "moves": [item[1] for item in entries],
        }

    def close(self):
        if self._ctx:
            self._lib.f_uci_destroy(self._ctx)
            self._ctx = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


# --- Python MCTS helpers retained for checkpoint_probe.py and --engine python fallback ---

@contextmanager
def _leaf(board, counts, root, select, root_edge=None):
    node, path = root, []
    try:
        while node.moves is not None:
            edge = root_edge if node is root and root_edge is not None else select(node)
            board.push(node.moves[edge])
            pos = key(board)
            counts[pos] += 1
            path.append((node, edge, pos))
            child = node.children.get(edge)
            if child is None:
                child = node.children[edge] = Node()
            node = child
        moves = request = None
        if node.terminal is None:
            moves = list(board.legal_moves)
            occurrences = counts[key(board)]
            node.terminal = terminal_value(board, occurrences, moves)
            if node.terminal is None:
                request = encode(board, occurrences), move_ids(board, moves)
        yield node, path, moves, request
    finally:
        for _, _, pos in reversed(path):
            board.pop()
            counts[pos] -= 1
            if counts[pos] == 0:
                del counts[pos]


def _backup(path, value):
    for parent, edge, _ in reversed(path):
        value = -value
        parent.n[edge] += 1
        parent.w[edge] += value
        parent.total += 1


def visit(board, counts, root):
    with _leaf(board, counts, root, Node.select) as (node, path, moves, request):
        if request is None:
            if not path:
                return False
            value = node.terminal
        else:
            prior, value = yield request
            node.expand(moves, request[1], prior, value)
        _backup(path, value)
    return True


def visit_batch(board, counts, root, predict, unvisited, size):
    in_flight, blocked = {}, {}
    leaves, requests = [], []
    deepest = 0

    def select(node):
        return node.select(in_flight.get(node), blocked.get(node))

    for slot in range(size):
        if len(blocked.get(root, ())) == len(root.moves):
            break  # Every reachable leaf is waiting for this batch.
        first = unvisited.popleft() if unvisited else None
        with _leaf(board, counts, root, select, first) as (node, path, moves, request):
            deepest = max(deepest, len(path))
            if request is None:
                _backup(path, node.terminal)
                if len(path) == 1 and node.terminal == -1.0:
                    return path[0][1], deepest, False
                continue
            leaves.append((node, path, moves))
            requests.append(request)
            if slot + 1 == size:
                break
            for parent, edge, _ in path:
                if parent not in in_flight:
                    in_flight[parent] = np.zeros_like(parent.n)
                in_flight[parent][edge] += 1
            # Exclude the queued leaf. A fully booked subtree blocks its edge one level up.
            for parent, edge, _ in reversed(path):
                edges = blocked.setdefault(parent, [])
                edges.append(edge)
                if len(edges) < len(parent.moves):
                    break
    if requests:
        answers = predict(requests)
        if len(answers) != len(requests):
            raise ValueError("predictor returned a different number of answers than requests")
        for (node, path, moves), (_, actions), (prior, value) in zip(leaves, requests, answers):
            node.expand(moves, actions, prior, value)
            _backup(path, value)
    return None, deepest, True
