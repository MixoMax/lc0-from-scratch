"""Visualize one ChessNet forward pass. Python 3.10+ and PyTorch 2.6+.

python -m pip install torch numpy python-chess "Pillow>=10"
python visualize_forward.py --checkpoint latest.pt --out forward
Use --details to render every convolution, batch norm and activation too.
Input history is empty for a bare FEN. No tree search or sampling is performed.
"""
import argparse
import csv
from functools import lru_cache
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

FEN = "r1bbk1nr/pp1n2pp/2pq4/3p1p2/5P2/1PP3PN/P2PPKBP/RNB4R w kq f6 6 13"
EXPECTED = """a2a3 a2a4 b1a3 b3b4 c1a3 c1b2 c3c4 d2d3 d2d4 e2e3 e2e4
f2e1 f2e3 f2f1 f2f3 f2g1 g2d5 g2e4 g2f1 g2f3 g3g4 h1d1 h1e1 h1f1 h1g1 h3g1 h3g5""".split()

# Original encoding.py and network.py, inlined to avoid project imports.
import struct

import chess
import numpy as np

PACK = struct.Struct("<40Q12b")
STATE_BYTES = PACK.size
MAX_LEGAL = 256
FULL = (1 << 64) - 1
CHECKERBOARD = chess.BB_DARK_SQUARES


def action_table():
    pairs = []
    for a in chess.SQUARES:
        for b in chess.SQUARES:
            dx = abs((a % 8) - (b % 8))
            dy = abs((a // 8) - (b // 8))
            if a != b and (dx == 0 or dy == 0 or dx == dy or dx * dy == 2):
                pairs.append((a, b, 0))
    for a in range(48, 56):
        for b in range(56, 64):
            if abs(a % 8 - b % 8) <= 1:
                pairs.extend((a, b, p) for p in (5, 4, 3, 2))
    assert len(pairs) == 1880
    return pairs


ACTIONS = action_table()
INDEX = {key: i for i, key in enumerate(ACTIONS)}
N_ACTIONS = len(ACTIONS)


def move_ids(board, moves):
    flip = 0 if board.turn else 56
    king = board.king(board.turn)

    def index(m):
        a, b = m.from_square, m.to_square
        if a == king and abs(b - a) == 2:
            b = a + 3 if b > a else a - 4
        return INDEX[a ^ flip, b ^ flip, m.promotion or 0]

    return np.fromiter(map(index, moves), dtype=np.uint16, count=len(moves))


def encode(board, occurrences):
    own = board.turn
    flip = 0 if own else 56
    masks = [board.pieces_mask(p, c) for c in (own, not own) for p in chess.PIECE_TYPES]
    counts = [v.bit_count() for v in masks]
    flags = (
        board.has_kingside_castling_rights(own),
        board.has_queenside_castling_rights(own),
        board.has_kingside_castling_rights(not own),
        board.has_queenside_castling_rights(not own),
    )
    masks.extend(FULL * f for f in flags)
    masks.extend(
        (
            board.occupied_co[own],
            board.occupied_co[not own],
            board.checkers_mask(),
            0 if board.ep_square is None else 1 << board.ep_square,
        )
    )
    if flip:
        masks = [int.from_bytes(v.to_bytes(8, "little"), "big") for v in masks]
    masks.extend((FULL * (occurrences >= 2), FULL * (occurrences >= 3)))
    for m in reversed(board.move_stack[-8:]):
        masks.extend((1 << (m.from_square ^ flip), 1 << (m.to_square ^ flip)))
    masks.extend([0] * (38 - len(masks)))
    masks.extend(
        (
            CHECKERBOARD,
            FULL
            * (counts[2] == counts[8] == 1 and (board.bishops & CHECKERBOARD).bit_count() == 1),
        )
    )
    balance = [a - b for a, b in zip(counts[:6], counts[6:])]
    return PACK.pack(*masks, *balance, min(100, board.halfmove_clock), *counts[:5])

import torch
from torch import nn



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
        scalars = scalars.float()
        scalars[:, 6] /= 100
        scalars[:, :6] /= 8
        scalars[:, 7:] /= 8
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


def load_net(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    weights = state.get("model", state.get("state_dict", state))
    for prefix in ("module.", "_orig_mod."):
        if all(k.startswith(prefix) for k in weights):
            weights = {k[len(prefix):]: v for k, v in weights.items()}
    if "stem.0.weight" not in weights:
        raise ValueError("Expected a ChessNet checkpoint with model weights.")
    width = weights["stem.0.weight"].shape[0]
    depth = sum(k.startswith("tower.") and k.endswith(".path.0.weight") for k in weights)
    net = ChessNet(width, depth, weights["qk.weight"].shape[0] // 2)
    net.load_state_dict(weights, strict=True)
    print(f"{path}   step {state.get('step', '?')}   width {width}   blocks {depth}")
    return net.eval()


@torch.inference_mode()
def capture(net, board, occurrences, details):
    moves = sorted(board.legal_moves, key=str)
    if not moves:
        raise ValueError("Position has no legal moves.")
    ids = torch.tensor(move_ids(board, moves).astype(np.int64))[None]
    packed = torch.frombuffer(bytearray(encode(board, occurrences)), dtype=torch.uint8)[None]
    data, handles = {}, []

    def save(name, t):
        data[name] = t[0].detach().cpu().numpy().copy()

    def hook(name):
        return lambda module, args, output: save(name, output)

    handles.append(net.stem.register_forward_pre_hook(lambda module, args: save("input", args[0])))
    stages = {"stem", "qk", "promotion", "value.2", "value.5"}
    for name, layer in net.named_modules():
        if name in stages or isinstance(layer, Block) or (details and not list(layer.children())):
            handles.append(layer.register_forward_hook(hook(name)))
    try:
        policy, value = net(packed)
    finally:
        for h in handles:
            h.remove()
    legal = legal_logits(policy, ids)
    save("policy", policy)
    save("legal_logits", legal)
    save("priors", legal.softmax(1))
    save("wdl_logits", value)
    save("wdl", value.softmax(1))
    if not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError("Non-finite network output")
    return data, ids[0].numpy(), [str(m) for m in moves]


@lru_cache(None)
def font(size, pieces=False):
    for name in (["DejaVuSans.ttf", "seguisym.ttf", "Apple Symbols.ttf"] if pieces
                 else ["DejaVuSans-Bold.ttf", "arialbd.ttf"]):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return None if pieces else ImageFont.load_default(size=size)


def label(d, xy, s, size=16, anchor="mm"):
    d.text(xy, s, font=font(size), fill="white", anchor=anchor,
           stroke_width=1, stroke_fill="#183548")


def color(t, dark):
    # Zero is blue, large positives red and negatives deeper navy.
    a = (62, 135, 182) if dark else (94, 169, 214)
    b = ((185, 57, 73) if dark else (218, 102, 117)) if t >= 0 else (12, 32, 71)
    return tuple(round(x + (y-x)*min(1, abs(t))) for x, y in zip(a, b))


def plane(a, scale, board=None):
    im = Image.new("RGB", (432,432))
    d = ImageDraw.Draw(im)
    for r, row in enumerate(a[::-1]):
        for c, v in enumerate(row):
            x, y = 54*c, 54*r
            d.rectangle((x,y,x+53,y+53), color(float(v)/scale, (r+c)%2))
            if board is not None and font(47, True):
                piece = board.piece_at(chess.square(c, 7-r if board.turn else r))
                if piece:
                    d.text((x+27,y+26), piece.unicode_symbol(), font=font(47, True),
                           anchor="mm", fill="#22415b" if not piece.color else "#cfeafa")
            s = f"{v:.3g}"
            label(d, (x+27,y+27), s, 23 if len(s)<3 else min(16, 68//len(s)))
    return im


def render_maps(folder, name, a, board, grids):
    # A single scale across all channels of this stage, also recorded in stats.csv.
    scale = max(float(np.max(np.abs(a))), 1e-12)
    stride = min(40, max(8, 1700//max(1,len(a)-1)))
    stack = Image.new("RGBA", (stride*(len(a)-1)+326,604))
    for i, channel in enumerate(a):
        if i%12 == 0 and grids:
            sheet = Image.new("RGB", (1808, 64+474*min(3,(len(a)-i+3)//4)), "#112636")
            pen = ImageDraw.Draw(sheet)
            label(pen, (14,30), f"{name}    /    min {a.min():.4g}    max {a.max():.4g}", 22, "lm")
        tile = plane(channel, scale, board if name.endswith("_input") else None)
        if grids:
            x,y = 10+452*(i%4), 64+474*((i%12)//4)
            label(pen,(x,y+15),f"Channel {i}",17,"lm")
            sheet.paste(tile,(x,y+34))
            if i%12==11 or i+1==len(a):
                sheet.save(folder/f"{name}_channels_{i//12:03}.png", compress_level=2)
        frame = Image.new("RGBA",(440,440),"#172630")
        frame.paste(tile,(4,4))
        slant = frame.transform((320,600), Image.Transform.AFFINE,
                                (440/320,0,0,-0.5,1,0), Image.Resampling.BICUBIC)
        stack.alpha_composite(slant,(3+stride*i,2))
    stack.save(folder/f"{name}.png", compress_level=2)


def output_image(folder, moves, data):
    p, w = data["priors"], data["wdl"]
    im = Image.new("RGB",(1080,244+38*len(p)),"#102433")
    d = ImageDraw.Draw(im)
    label(d,(30,34),f"Side to move     /     Win − loss   {w[0]-w[2]:+.4f}",26,"lm")
    for j,(title,v) in tqdm(enumerate(zip(("Win","Draw","Loss"),w))):
        x=30+j*342
        d.rectangle((x,68,x+334,126), color(float(v),j%2))
        label(d,(x+167,97),f"{title}   {v:.2%}",22)
    for x,s in [(30,"Move"),(148,"Logit"),(310,"Probability relative to top move"),(924,"Prior")]:
        label(d,(x,172),s,19,"lm")
    for rank,i in tqdm(enumerate(np.argsort(-p))):
        y=211+38*rank
        d.rectangle((24,y-17,1056,y+17),("#21455e","#193a50")[rank%2])
        d.rectangle((310,y-12,310+580*float(p[i]/p.max()),y+12),color(float(p[i]/p.max()),rank%2))
        for x,s in [(32,moves[i]),(148,f"{data['legal_logits'][i]:+.4f}"),(924,f"{p[i]:.3%}")]:
            label(d,(x,y),s,18,"lm")
    im.save(folder/"output.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=Path("latest.pt"))
    parser.add_argument("--out", type=Path, default=Path("forward"))
    parser.add_argument("--fen", default=FEN)
    parser.add_argument("--occurrences", type=int, default=1)
    parser.add_argument("--details", action="store_true", help="Include internal layers")
    parser.add_argument("--stacks-only", action="store_true", help="Skip channel sheets")
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"Missing checkpoint {args.checkpoint}. Supply --checkpoint PATH.")
    board = chess.Board(args.fen)
    data, ids, moves = capture(load_net(args.checkpoint),board,args.occurrences,args.details)
    if args.fen == FEN and moves != EXPECTED:
        raise ValueError(f"Unexpected legal moves {moves}")
    out = args.out
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/"activations.npz", **data, action_ids=ids, moves=moves,
                        fen=args.fen, occurrences=args.occurrences)
    output_image(out,moves,data)
    with (out/"moves.csv").open("w", newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["uci","action_id","logit","probability"])
        for i in np.argsort(-data["priors"]):
            writer.writerow([moves[i],ids[i],data["legal_logits"][i],data["priors"][i]])
    with (out/"stats.csv").open("w", newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["stage","shape","min","max","mean","std"])
        for i,(key,a) in enumerate(data.items()):
            name=f"{i:03}_{key.replace('.', '_')}"
            writer.writerow([key,str(a.shape),a.min(),a.max(),a.mean(),a.std()])
            if a.ndim==3:
                render_maps(out,name,a,board,not args.stacks_only)
            elif key.startswith("value."):
                # Dense layers have no square coordinates. Show units in index order.
                im=Image.new("RGB",(960,56+52*((len(a)+7)//8)),"#102433")
                d=ImageDraw.Draw(im)
                label(d,(16,26),f"{key}    /    {len(a)} units",20,"lm")
                scale=max(float(abs(a).max()),1e-12)
                for j,v in enumerate(a):
                    x,y=120*(j%8),56+52*(j//8)
                    d.rectangle((x,y,x+119,y+51),color(float(v)/scale,(j+j//8)%2))
                    label(d,(x+60,y+26),f"{v:.5g}")
                im.save(out/f"{name}.png")
    print("W/D/L", data["wdl"], "  Highest prior", moves[data["priors"].argmax()])
    print(out.resolve())


if __name__ == "__main__":
    main()
