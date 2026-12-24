import math

import torch
from torch import nn
from torch.nn import functional as F

from encoding import ACTIONS, N_ACTIONS


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.path = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
        )

    def forward(self, x):
        return (x + self.path(x)).relu()


class ChessNet(nn.Module):
    def __init__(self, width, blocks, key_size=None):
        super().__init__()
        key_size = key_size or max(16, width // 2)
        self.stem = nn.Sequential(
            nn.Conv2d(52, width, 3, padding=1, bias=False), nn.BatchNorm2d(width), nn.ReLU()
        )
        self.tower = nn.Sequential(*(Block(width) for _ in range(blocks)))
        self.qk = nn.Conv2d(width, 2 * key_size, 1)
        self.promotion = nn.Conv2d(width, 4, 1)
        self.value = nn.Sequential(
            nn.Conv2d(width, 2, 1, bias=False),
            nn.BatchNorm2d(2),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(128, 48),
            nn.ReLU(),
            nn.Linear(48, 3),
        )
        self.scale = key_size**-0.5
        self.register_buffer(
            "pairs", torch.tensor([64 * a + b for a, b, p in ACTIONS]), persistent=False
        )
        self.register_buffer(
            "promos", torch.tensor([(p - 2) * 64 + a for a, b, p in ACTIONS if p]), persistent=False
        )
        self.register_buffer("bits", torch.arange(8, dtype=torch.uint8), persistent=False)
        self.register_buffer(
            "scalar_scale",
            torch.tensor([1.0 / 8.0] * 6 + [1.0 / 100.0] + [1.0 / 8.0] * 5, dtype=torch.float32).reshape(
                1, 12, 1, 1
            ),
            persistent=False,
        )

    def forward(self, packed):
        n = packed.shape[0]
        masks = ((packed[:, :320, None] >> self.bits) & 1).reshape(n, 40, 8, 8)
        if packed.device.type == "xla":
            # Decode signed bytes arithmetically to avoid a dtype-reinterpreting view.
            raw = packed[:, 320:].to(torch.int32)
            scalars = torch.where(raw >= 128, raw - 256, raw).reshape(n, 12, 1, 1)
        else:
            scalars = packed[:, 320:].contiguous().view(torch.int8).reshape(n, 12, 1, 1)
        # Scale counts and clocks to a useful range for a small network.
        scalars = scalars.float() * self.scalar_scale
        x = torch.cat((masks, scalars.expand(-1, -1, 8, 8)), 1)
        if packed.device.type != "xla":
            x = x.contiguous(memory_format=torch.channels_last)
        x = self.tower(self.stem(x))
        q, k = self.qk(x).flatten(2).chunk(2, 1)
        pairs = (q.transpose(1, 2) @ k).flatten(1).index_select(1, self.pairs) * self.scale
        offsets = self.promotion(x).flatten(1).index_select(1, self.promos)
        policy = torch.cat((pairs[:, :-88], pairs[:, -88:] + offsets), 1)
        return policy, self.value(x)


def legal_logits(policy, ids):
    # N_ACTIONS is the padding sentinel. Every example has at least one legal move.
    return (
        policy.float().gather(1, ids.clamp_max(N_ACTIONS - 1)).masked_fill(ids == N_ACTIONS, -1e9)
    )


class RMSNorm2d(nn.Module):
    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x):
        x_f = x.float()
        rms = torch.sqrt(x_f.square().mean(dim=1, keepdim=True) + self.eps)
        return ((x_f / rms) * self.gamma.float() + self.beta.float()).to(x.dtype)


class SEBlock(nn.Module):
    def __init__(self, width, se_channels):
        super().__init__()
        self.fc1 = nn.Linear(2 * width, se_channels, bias=True)
        self.fc2 = nn.Linear(se_channels, 2 * width, bias=True)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        mean = x.mean(dim=(2, 3))
        mx = x.amax(dim=(2, 3))
        g = torch.cat((mean, mx), dim=1)
        s, b = self.fc2(F.relu(self.fc1(g))).chunk(2, dim=1)
        return x * torch.sigmoid(s[:, :, None, None]) + b[:, :, None, None]


class PreActSEBlock(nn.Module):
    def __init__(self, width, se_channels, blocks):
        super().__init__()
        self.norm1 = RMSNorm2d(width)
        self.conv1 = nn.Conv2d(width, width, 3, padding=1, bias=True)
        self.norm2 = RMSNorm2d(width)
        self.conv2 = nn.Conv2d(width, width, 3, padding=1, bias=True)
        with torch.no_grad():
            self.conv2.weight.mul_(1.0 / math.sqrt(2.0 * max(1, blocks)))
        self.se = SEBlock(width, se_channels)

    def forward(self, x):
        return x + self.se(self.conv2(F.relu(self.norm2(self.conv1(F.relu(self.norm1(x)))))))


class ChessNetV2(nn.Module):
    def __init__(self, width=256, blocks=12, key_size=None, se_channels=None):
        super().__init__()
        key_size = key_size or max(64, width // 4)
        se_channels = se_channels or max(64, width // 4)
        soft_key_size = max(32, key_size // 2)
        self.width = width
        self.blocks = blocks
        self.key_size = key_size
        self.se_channels = se_channels
        self.soft_key_size = soft_key_size
        self.scale = key_size**-0.5
        self.soft_scale = soft_key_size**-0.5

        self.stem = nn.Conv2d(64, width, 3, padding=1, bias=True)
        self.tower = nn.Sequential(*(PreActSEBlock(width, se_channels, blocks) for _ in range(blocks)))
        self.final_norm = RMSNorm2d(width)

        # Policy head (QK + From+To promotion offsets).
        self.qk = nn.Conv2d(width, 2 * key_size, 1, bias=True)
        self.promo_from = nn.Conv2d(width, 4, 1, bias=True)
        self.promo_to = nn.Conv2d(width, 4, 1, bias=True)

        # Soft policy auxiliary head (T=4 target).
        self.soft_qk = nn.Conv2d(width, 2 * soft_key_size, 1, bias=True)
        self.soft_promo_from = nn.Conv2d(width, 4, 1, bias=True)
        self.soft_promo_to = nn.Conv2d(width, 4, 1, bias=True)

        # Value + MLH head.
        self.val_conv = nn.Conv2d(width, 8, 1, bias=False)
        self.val_norm = RMSNorm2d(8)
        self.val_fc1 = nn.Linear(512, 128, bias=True)
        self.val_fc2 = nn.Linear(128, 3, bias=True)
        self.mlh_fc = nn.Linear(128, 1, bias=True)

        self.register_buffer(
            "pairs", torch.tensor([64 * a + b for a, b, p in ACTIONS], dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "promo_from_idx",
            torch.tensor([(p - 2) * 64 + a for a, b, p in ACTIONS if p], dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "promo_to_idx",
            torch.tensor([(p - 2) * 64 + b for a, b, p in ACTIONS if p], dtype=torch.long),
            persistent=False,
        )
        self.register_buffer("bits", torch.arange(8, dtype=torch.uint8), persistent=False)
        scale = torch.zeros(64, dtype=torch.float32)
        scale[:40] = 1.0
        scale[40:46] = 1.0 / 8.0
        scale[46] = 1.0 / 100.0
        scale[47:52] = 1.0 / 8.0
        self.register_buffer("input_scale", scale.reshape(1, 64, 1, 1), persistent=False)

    def _policy_head(self, h, qk_layer, pf_layer, pt_layer, scale):
        q, k = qk_layer(h).flatten(2).chunk(2, dim=1)
        pairs = (q.float().transpose(1, 2) @ k.float()).flatten(1).index_select(1, self.pairs) * scale
        pf = pf_layer(h).float().flatten(1).index_select(1, self.promo_from_idx)
        pt = pt_layer(h).float().flatten(1).index_select(1, self.promo_to_idx)
        return torch.cat((pairs[:, :-88], pairs[:, -88:] + pf + pt), dim=1)

    def forward(self, x, return_aux=False):
        if x.ndim == 2:
            n = x.shape[0]
            masks = ((x[:, :320, None] >> self.bits) & 1).reshape(n, 40, 8, 8).float()
            if x.device.type == "xla":
                raw = x[:, 320:].to(torch.int32)
                scalars = torch.where(raw >= 128, raw - 256, raw).reshape(n, 12, 1, 1).float()
            else:
                scalars = x[:, 320:].contiguous().view(torch.int8).reshape(n, 12, 1, 1).float()
            pad = torch.zeros((n, 12, 8, 8), dtype=torch.float32, device=x.device)
            x_in = torch.cat((masks, scalars.expand(-1, -1, 8, 8), pad), dim=1) * self.input_scale
        elif x.ndim == 4:
            x_in = x.permute(0, 3, 1, 2).float() * self.input_scale
        else:
            raise ValueError(f"expected 2D packed or 4D NHWC input, got shape {tuple(x.shape)}")

        if self.stem.weight.dtype != x_in.dtype and not torch.is_autocast_enabled(x.device.type):
            x_in = x_in.to(self.stem.weight.dtype)
        if x.device.type != "xla":
            x_in = x_in.contiguous(memory_format=torch.channels_last)

        h = F.relu(self.final_norm(self.tower(self.stem(x_in))))
        policy = self._policy_head(h, self.qk, self.promo_from, self.promo_to, self.scale)

        vh = F.relu(self.val_norm(self.val_conv(h)))
        vh = vh.contiguous().reshape(vh.shape[0], -1)
        vh = F.relu(self.val_fc1(vh))
        wdl = self.val_fc2(vh).float()

        if not return_aux:
            return policy, wdl

        soft_policy = self._policy_head(
            h, self.soft_qk, self.soft_promo_from, self.soft_promo_to, self.soft_scale
        )
        mlh = F.softplus(self.mlh_fc(vh)).float().squeeze(-1)
        return policy, wdl, soft_policy, mlh


def build_model(cfg):
    arch = cfg.get("arch", "v1")
    if arch == "v2":
        return ChessNetV2(
            width=cfg["width"],
            blocks=cfg["blocks"],
            key_size=cfg.get("key_size"),
            se_channels=cfg.get("se_channels"),
        )
    if arch == "v1":
        return ChessNet(
            width=cfg["width"],
            blocks=cfg["blocks"],
            key_size=cfg.get("key_size"),
        )
    raise ValueError(f"unsupported architecture: {arch!r}")


def load_model_from_checkpoint(state, device=None):
    fmt = state.get("format", 1)
    if fmt not in (1, 2):
        raise ValueError(f"unsupported checkpoint format: {fmt}")
    cfg = dict(state.get("config", {}))
    arch_override = state.get("architecture")
    if fmt == 2:
        arch = "v2"
        cfg.setdefault("arch", "v2")
    else:
        arch = (
            arch_override.get("arch")
            if isinstance(arch_override, dict) and "arch" in arch_override
            else cfg.get("arch", "v1")
        )
        cfg.setdefault("arch", arch)
    build_cfg = dict(cfg)
    if isinstance(arch_override, dict):
        build_cfg.update(arch_override)
    build_cfg["arch"] = arch
    model = build_model(build_cfg)
    model.load_state_dict(state["model"])
    if device is not None:
        dev = torch.device(device)
        if dev.type == "xla":
            model = model.to(dev)
        else:
            model = model.to(dev, memory_format=torch.channels_last)
    return model, cfg, arch
