"""Leaf batch evaluators (local PyTorch GPU/CPU/TPU and mock CPU benchmark)."""

import copy

import numpy as np

from encoding import MAX_LEGAL, N_ACTIONS, STATE_BYTES
from status import status_phase


class BaseEvaluator:
    """Shared-memory gather/scatter loop around a batched leaf evaluator."""

    def __init__(self, cap, fixed_batch=False):
        self.cap = cap
        self.fixed_batch = fixed_batch
        self.s = None
        self.a = None
        self.y = None

    def eval_batch(self, count, width):
        raise NotImplementedError

    def serve(self, actors, messages):
        rows_per_slot = getattr(actors, "rows_per_slot", actors.games)
        width = self.a.shape[1] if self.fixed_batch else max(m[1] for m in messages)
        total = len(messages) * rows_per_slot
        notify = getattr(actors, "notify_slot", None)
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
                self.s[dst] = xs[src]
                self.a[dst, :width] = ids[src, :width]
                spans.append((idx, src, dst))
                at += n
            rows = self.cap if self.fixed_batch else count
            if count < rows:
                self.s[count:rows] = self.s[count - 1]
                self.a[count:rows] = self.a[count - 1]
            self.eval_batch(count, width)
            for idx, src, dst in spans:
                target = actors.views[idx][2]
                target[src, :width] = self.y[dst, :width]
                target[src, -1] = self.y[dst, width]
                if src.stop == rows_per_slot:
                    if notify is not None:
                        notify(idx)
                    else:
                        actors.events[idx].set()
            batches += 1
        return batches

    def sync_weights(self, model):
        pass

    def reset_stats(self):
        pass

    def close(self):
        pass


class LocalTorchEvaluator(BaseEvaluator):
    """Local PyTorch evaluator backed by pinned host buffers when using CUDA."""

    def __init__(self, net, device, dtype, cap):
        import torch

        super().__init__(cap, fixed_batch=device.type == "xla")
        with status_phase(
            "evaluator", f"initializing PyTorch evaluator (device={device}, cap={cap})"
        ):
            self.net = copy.deepcopy(net).eval().requires_grad_(False)
            self.device = device
            self.dtype = dtype
            pin = device.type == "cuda"
            self.states = torch.empty((cap, STATE_BYTES), dtype=torch.uint8, pin_memory=pin)
            self.ids = torch.empty((cap, MAX_LEGAL), dtype=torch.int32, pin_memory=pin)
            self.out = torch.empty((cap, MAX_LEGAL + 1), dtype=torch.float32, pin_memory=pin)
            self.s = self.states.numpy()
            self.a = self.ids.numpy()
            self.y = self.out.numpy()

    def eval_batch(self, count, width):
        import torch

        from hardware import amp
        from network import legal_logits

        tpu = self.device.type == "xla"
        rows = self.cap if tpu else count
        with torch.inference_mode(), amp(self.device, self.dtype):
            x = self.states[:rows].to(self.device, non_blocking=True)
            ids = self.ids[:rows, :width].to(self.device, dtype=torch.long, non_blocking=True)
            p, v = self.net(x)
            probs = legal_logits(p, ids).softmax(1)
            wdl = v.float().softmax(1)
            result = torch.cat((probs, (wdl[:, 0] - wdl[:, 2])[:, None]), 1)
            if tpu:
                import torch_xla

                torch_xla.sync()
                self.out.copy_(result.cpu())
            else:
                self.out[:count, : width + 1].copy_(result)

    def sync_weights(self, model):
        self.net.load_state_dict(model.state_dict())


def wire_stats(leaves, legal_moves, elapsed):
    if elapsed <= 0 or leaves <= 0:
        return {
            "avg_legal_moves": 0.0,
            "wire_raw_up_mbps": 0.0,
            "wire_compact_up_mbps": 0.0,
            "wire_fp16_down_mbps": 0.0,
        }
    return {
        "avg_legal_moves": round(legal_moves / leaves, 1),
        "wire_raw_up_mbps": round((leaves * STATE_BYTES + legal_moves * 2) * 8 / 1e6 / elapsed, 2),
        "wire_compact_up_mbps": round((leaves * 48 + legal_moves * 1.5) * 8 / 1e6 / elapsed, 2),
        "wire_fp16_down_mbps": round((leaves * 2 + legal_moves * 2) * 8 / 1e6 / elapsed, 2),
    }


class MockEvaluator(BaseEvaluator):
    """Pure-NumPy uniform-prior / zero-value evaluator for CPU self-play benchmarking."""

    def __init__(self, cap):
        super().__init__(cap, fixed_batch=False)
        self.s = np.empty((cap, STATE_BYTES), dtype=np.uint8)
        self.a = np.empty((cap, MAX_LEGAL), dtype=np.int32)
        self.y = np.empty((cap, MAX_LEGAL + 1), dtype=np.float32)
        self.total_legal = 0

    def eval_batch(self, count, width):
        valid = self.a[:count, :width] != N_ACTIONS
        counts = valid.sum(axis=1)
        inv = np.where(counts > 0, 1.0 / np.maximum(counts, 1), 0.0).astype(np.float32)
        np.multiply(valid, inv[:, None], out=self.y[:count, :width])
        self.y[:count, width] = 0.0
        self.total_legal += int(counts.sum())

    def reset_stats(self):
        self.total_legal = 0

    def wire_stats(self, leaves, elapsed):
        return wire_stats(leaves, self.total_legal, elapsed)
