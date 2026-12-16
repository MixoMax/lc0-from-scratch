"""Export raw ChessNet stem convolution weights, before batch normalization.

    python -m pip install torch numpy "Pillow>=10"
    python visualize_stem.py --checkpoint latest.pt
    python visualize_stem.py --filter 0 3 --individual

Each output filter contains 52 kernels. W[out, in, row, column] is displayed
in PyTorch cross-correlation order, with no spatial flip or BN folding.
Rows run from offset -1 to +1, top to bottom, in tensor coordinates.
The center multiplies the current square. No FEN or forward pass is needed.
"""
import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

PIECES = ["Pawn", "Knight", "Bishop", "Rook", "Queen", "King"]
NAMES = (
    [side + " " + p.lower() for side in ("Own", "Enemy") for p in PIECES]
    + ["Own castle K", "Own castle Q", "Enemy castle K", "Enemy castle Q",
       "Own occupied", "Enemy occupied", "Checkers", "En passant",
       "Occurrences ≥ 2", "Occurrences ≥ 3"]
    + [f"Ply -{i} {end}" for i in range(1, 9) for end in ("from", "to")]
    + ["Dark squares", "Opposite bishops"]
    + [p + " balance" for p in PIECES]
    + ["Halfmove clock"]
    + ["Own " + p.lower() + " count" for p in PIECES[:5]]
)
INK = "#112638"
WHITE = "#f3f9ff"
SIZE = 252


def read_weights(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
    matches = [k for k in state if k == "stem.0.weight" or k.endswith(".stem.0.weight")]
    if len(matches) != 1:
        raise ValueError(f"Expected one stem.0.weight tensor, found {matches}")
    w = state[matches[0]].detach().cpu()
    if w.ndim != 4 or tuple(w.shape[1:]) != (52, 3, 3) or not w.shape[0]:
        raise ValueError(f"Expected [width, 52, 3, 3], got {tuple(w.shape)}")
    if not w.is_floating_point() or not torch.isfinite(w).all():
        raise ValueError("Invalid stem weights. Expected finite floating-point values.")
    print(f"{path}  |  {matches[0]}  |  {tuple(w.shape)}  |  {w.dtype}")
    # Every bfloat16 value is exactly representable in float32.
    return (w.float() if w.dtype == torch.bfloat16 else w).numpy()


@lru_cache(None)
def font(size):
    for name in ("DejaVuSans-Bold.ttf", "arialbd.ttf", "Arial Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def color(t, odd=False):
    # Global symmetric scale. Preserve the checkerboard even at zero.
    base = (51, 101, 138) if odd else (66, 122, 161)
    end = ((191, 55, 74) if odd else (222, 90, 107)) if t > 0 else (
        (10, 40, 100) if odd else (17, 58, 130))
    return tuple(round(a + (b-a)*abs(t)**0.65) for a,b in zip(base,end))


def kernel_image(kernel, peak):
    tile = Image.new("RGB", (SIZE, SIZE), INK)
    pen = ImageDraw.Draw(tile)
    for (r,c), value in np.ndenumerate(kernel):
        x,y = 84*c,84*r
        v = float(value)
        pen.rectangle((x,y,x+83,y+83), color(v/peak if peak else 0, (r+c)%2))
        s = f"{v:+.4f}" if abs(v) >= 0.00005 else (f"{v:+.1e}" if v else "0")
        size = 17
        while size > 7 and pen.textlength(s,font=font(size)) > 78:
            size -= 1
        pen.text((x+42,y+42),s,anchor="mm",font=font(size),fill=WHITE,
                 stroke_width=1,stroke_fill=INK)
    return tile


def render(folder, index, weights, peak, individual):
    name = f"filter_{index:03d}"
    if individual:
        (folder/name).mkdir(exist_ok=True)
    sheet = Image.new("RGB",(1936, 8*302+136), INK)
    pen = ImageDraw.Draw(sheet)
    pen.text((22,20),f"Stem    /    Filter {index:03d}    /    52 input channels",
             font=font(34),fill=WHITE)
    pen.text((24,76),"Raw weights    •    Rows and columns follow PyTorch tensor order",
             font=font(20),fill="#aed0e8")
    for x in range(541):
        pen.line((1350+x,30,1350+x,53),fill=color(x/270-1))
    for x,v,anchor in [(1350,-peak,"lm"),(1620,0,"mm"),(1890,peak,"rm")]:
        pen.text((x,78),f"{v:+.5g}" if v else "0",font=font(20),anchor=anchor,fill=WHITE)

    stack = Image.new("RGBA",(51*36+204,364))
    for i,kernel in enumerate(weights):
        tile = kernel_image(kernel, peak)
        x,y = 20+274*(i%7),118+302*(i//7)
        pen.text((x,y+15),f"{i:02d}   {NAMES[i]}",anchor="lm",font=font(18),fill=WHITE)
        sheet.paste(tile,(x,y+34))
        if individual:
            tile.save(folder/name/f"channel_{i:02d}.png")
        frame = Image.new("RGBA",(260,260),INK)
        frame.paste(tile,(4,4))
        slant = frame.transform((196,358),Image.Transform.AFFINE,
                                (260/196,0,0,-0.5,1,0),Image.Resampling.BICUBIC)
        stack.alpha_composite(slant,(4+36*i,3))
    # Use the empty cells at the end of the last row for filter statistics.
    for j,line in enumerate(["468 coefficients",f"Minimum   {weights.min():+.6g}",
                             f"Maximum   {weights.max():+.6g}",
                             f"Mean         {weights.mean(dtype=np.float64):+.6g}"]):
        pen.text((900,2290+j*46),line,font=font(25),fill=WHITE)
    sheet.save(folder/f"{name}.png",compress_level=2)
    stack.save(folder/f"{name}_stack.png",compress_level=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint",type=Path,default=Path("latest.pt"))
    parser.add_argument("--out",type=Path,default=Path("stem_weights"))
    parser.add_argument("--filter",type=int,nargs="+",help="Zero-based output filter indices")
    parser.add_argument("--individual",action="store_true",help="Also save each 3x3 kernel separately")
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"Cannot find {args.checkpoint}. Specify --checkpoint PATH.")
    w = read_weights(args.checkpoint)
    chosen = args.filter or range(len(w))
    if any(i < 0 or i >= len(w) for i in chosen):
        parser.error(f"Filter index must be between 0 and {len(w)-1}.")
    args.out.mkdir(parents=True,exist_ok=True)
    np.save(args.out/"stem_weights.npy",w,allow_pickle=False)
    peak = float(np.abs(w).max())
    for i in chosen:
        render(args.out,i,w[i],peak,args.individual)
        print(f"Saved filter {i} to {args.out}",flush=True)


if __name__ == "__main__":
    main()
