"""A compact U-Net velocity network v_theta(x_t, t) whose size comes from a YAML file.

The design follows the DDPM U-Net (Ho et al. 2020), which is also what Lipman et al.
(2023) and TorchCFM use for image flow matching:
  * sinusoidal embedding of t -> MLP -> added inside every residual block
  * ResBlocks with GroupNorm + SiLU, downsample/upsample by 2 between levels
  * self-attention at the lower resolutions
  * skip connections from the encoder to the decoder

Sizes are NAMED entries in configs/arch_sizes.yaml (the "architecture size" experiment
axis). Pick one with `--arch <name>`; see configs/README.md for how width/depth map to fields.

    python -m src.unet --list                       # every size + parameter count
    python -m src.unet --list --arch_config configs/other.yaml
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_ARCH_CONFIG = str(Path(__file__).resolve().parent.parent / "configs" / "arch_sizes.yaml")
ARCH_FIELDS = ("base_ch", "ch_mult", "num_res_blocks", "attn_res", "num_heads", "dropout")


def load_arch_sizes(path: str | None = None) -> dict[str, dict]:
    """Read the YAML and return {name: fully-resolved settings}, in file order."""
    import yaml

    path = path or DEFAULT_ARCH_CONFIG
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    defaults = raw.get("defaults") or {}
    sizes = raw.get("sizes") or {}
    if not sizes:
        raise ValueError(f"{path} has no entries under `sizes:`")
    out = {}
    for name, fields in sizes.items():
        fields = fields or {}
        unknown = set(fields) - set(ARCH_FIELDS)
        if unknown:
            raise ValueError(f"size '{name}' in {path} has unknown field(s) {sorted(unknown)}; "
                             f"allowed: {list(ARCH_FIELDS)}")
        cfg = {**defaults, **fields}
        missing = [k for k in ARCH_FIELDS if k not in cfg]
        if missing:
            raise ValueError(f"size '{name}' in {path} is missing {missing} (and no default given)")
        cfg["ch_mult"] = [int(m) for m in cfg["ch_mult"]]
        cfg["attn_res"] = [int(r) for r in (cfg["attn_res"] or [])]
        out[str(name)] = cfg
    return out


def resolve_arch(name: str, path: str | None = None) -> dict:
    sizes = load_arch_sizes(path)
    if name not in sizes:
        raise SystemExit(f"--arch '{name}' is not in {path or DEFAULT_ARCH_CONFIG}. "
                         f"Available sizes: {', '.join(sizes)}")
    return sizes[name]


def timestep_embedding(t: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    """Sinusoidal embedding of continuous t in [0, 1] (scaled by 1000 like DDPM timesteps)."""
    t = t * 1000.0
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t[:, None].float() * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


def norm(ch: int) -> nn.GroupNorm:
    # Up to 32 groups (~4+ channels each), lowered until it divides ch, so any width works.
    g = max(1, min(32, ch // 4))
    while ch % g:
        g -= 1
    return nn.GroupNorm(num_groups=g, num_channels=ch)


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, emb_dim: int, dropout: float):
        super().__init__()
        self.norm1 = norm(in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.emb = nn.Linear(emb_dim, out_ch)
        self.norm2 = norm(out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        nn.init.zeros_(self.conv2.weight)  # each block starts as identity: stabilises early training
        nn.init.zeros_(self.conv2.bias)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.emb(F.silu(emb))[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip(x)


class AttnBlock(nn.Module):
    def __init__(self, ch: int, heads: int = 4):
        if ch % heads:
            raise ValueError(f"attention channels {ch} not divisible by num_heads {heads}")
        super().__init__()
        self.norm = norm(ch)
        self.qkv = nn.Conv2d(ch, ch * 3, 1)
        self.proj = nn.Conv2d(ch, ch, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.heads = heads

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(B, 3, self.heads, C // self.heads, H * W).unbind(1)
        # -> (B, heads, HW, d). .contiguous() matters: the fused CUDA attention kernels need aligned
        # memory, and a transposed view with a tiny HW (e.g. 2x2 = 4 tokens in a deep U-Net's middle)
        # fails with "query is not correctly aligned (strideM)".
        q, k, v = (t.transpose(-1, -2).contiguous() for t in (q, k, v))
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(-1, -2).reshape(B, C, H, W)
        return x + self.proj(out)


class UNet(nn.Module):
    def __init__(self, image_size=64, in_ch=3, base_ch=64, ch_mult=(1, 2, 2, 2), num_res_blocks=2,
                 attn_res=(16,), num_heads=4, dropout=0.1):
        super().__init__()
        n_down = len(ch_mult) - 1
        if image_size % (2 ** n_down):
            ok = [2 ** n_down * k for k in range(1, 9)]
            raise ValueError(
                f"image_size {image_size} can't be halved {n_down} times cleanly (ch_mult has {len(ch_mult)} "
                f"levels). Use an image size divisible by {2 ** n_down} (e.g. {ok[:6]}) or fewer ch_mult levels.")
        emb_dim = base_ch * 4
        self.base_ch = base_ch
        self.time_mlp = nn.Sequential(nn.Linear(base_ch, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        self.in_conv = nn.Conv2d(in_ch, base_ch, 3, padding=1)

        # ---- encoder ----
        self.down = nn.ModuleList()
        chans = [base_ch]
        ch, res = base_ch, image_size
        for level, mult in enumerate(ch_mult):
            for _ in range(num_res_blocks):
                blocks = [ResBlock(ch, base_ch * mult, emb_dim, dropout)]
                ch = base_ch * mult
                if res in attn_res:
                    blocks.append(AttnBlock(ch, num_heads))
                self.down.append(nn.ModuleList(blocks))
                chans.append(ch)
            if level != len(ch_mult) - 1:
                self.down.append(nn.ModuleList([nn.Conv2d(ch, ch, 3, stride=2, padding=1)]))
                chans.append(ch)
                res //= 2

        # ---- middle ----
        self.mid = nn.ModuleList([ResBlock(ch, ch, emb_dim, dropout), AttnBlock(ch, num_heads), ResBlock(ch, ch, emb_dim, dropout)])

        # ---- decoder ----
        self.up = nn.ModuleList()
        for level, mult in reversed(list(enumerate(ch_mult))):
            for i in range(num_res_blocks + 1):
                blocks = [ResBlock(ch + chans.pop(), base_ch * mult, emb_dim, dropout)]
                ch = base_ch * mult
                if res in attn_res:
                    blocks.append(AttnBlock(ch, num_heads))
                if level != 0 and i == num_res_blocks:
                    blocks.append(nn.Upsample(scale_factor=2, mode="nearest"))
                    blocks.append(nn.Conv2d(ch, ch, 3, padding=1))
                    res *= 2
                self.up.append(nn.ModuleList(blocks))

        self.out = nn.Sequential(norm(ch), nn.SiLU(), nn.Conv2d(ch, in_ch, 3, padding=1))

        reached = [image_size // 2 ** i for i in range(len(ch_mult))]
        unused = [r for r in attn_res if r not in reached]
        if unused:
            print(f"[unet] warning: attn_res {unused} never reached (resolutions are {reached}); ignored")
        if any(r >= 32 for r in attn_res if r in reached):
            print(f"[unet] warning: attention at {[r for r in attn_res if r >= 32]}px is very memory-hungry "
                  f"(cost grows with (pixels)^2 = {max(attn_res) ** 4:,} scores per head per image)")
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    @staticmethod
    def _run(blocks, h, emb):
        for b in blocks:
            h = b(h, emb) if isinstance(b, ResBlock) else b(h)
        return h

    def forward(self, x, t):
        if t.ndim == 0:
            t = t.expand(x.shape[0])
        emb = self.time_mlp(timestep_embedding(t, self.base_ch))
        h = self.in_conv(x)
        hs = [h]
        for blocks in self.down:
            h = self._run(blocks, h, emb)
            hs.append(h)
        h = self._run(self.mid, h, emb)
        for blocks in self.up:
            h = torch.cat([h, hs.pop()], dim=1)
            h = self._run(blocks, h, emb)
        return self.out(h)


def build_unet(arch_params: dict, image_size: int) -> UNet:
    """arch_params: one resolved entry from load_arch_sizes()."""
    p = dict(arch_params)
    return UNet(image_size=image_size, base_ch=p["base_ch"], ch_mult=tuple(p["ch_mult"]),
                num_res_blocks=p["num_res_blocks"], attn_res=tuple(p["attn_res"]),
                num_heads=p["num_heads"], dropout=p["dropout"])


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def main():
    ap = argparse.ArgumentParser(description="List the named sizes in an arch config with parameter counts.")
    ap.add_argument("--arch_config", default=DEFAULT_ARCH_CONFIG)
    ap.add_argument("--image_size", type=int, default=64)
    ap.add_argument("--list", action="store_true", help="(default action) print every size")
    a = ap.parse_args()
    print(f"{a.arch_config}  (image_size={a.image_size})")
    print(f"{'name':<14}{'params':>10}  base_ch  ch_mult        res_blocks  attn_res  heads  dropout  levels (px)")
    for name, c in load_arch_sizes(a.arch_config).items():
        try:
            n = f"{count_params(build_unet(c, a.image_size)) / 1e6:>9.2f}M"
        except ValueError:
            n = f"{'n/a':>10}"  # this size can't be built at this image size
        levels = " -> ".join(str(a.image_size // 2 ** i) for i in range(len(c["ch_mult"])))
        print(f"{name:<14}{n}  {c['base_ch']:<7}  {str(c['ch_mult']):<13}  "
              f"{c['num_res_blocks']:<10}  {str(c['attn_res']):<8}  {c['num_heads']:<5}  {c['dropout']:<7}  {levels}")


if __name__ == "__main__":
    main()
