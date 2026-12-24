import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_max_scale_tile(X, OUT, H, W, sf,
                         BH: tl.constexpr, BW: tl.constexpr,
                         T_H: tl.constexpr, T_W: tl.constexpr):
    r = tl.program_id(0)
    i0 = r // T_W
    i1 = r % T_W
    base = X + (r * T_H * T_W).to(tl.int64)
    row_off = tl.arange(0, BH)
    col_off = tl.arange(0, BW)
    rr = i0 * T_H + row_off
    cc = i1 * T_W + col_off
    mrow = (rr < H)[:, None]
    mcol = (cc < W)[None, :]
    m2 = mrow & mcol
    offs = rr[:, None] * W + cc[None, :]
    x = tl.load(base + offs, mask=m2, other=0.0)
    above = (rr[:, None] > cc[None, :])
    tri = tl.where(above, 0.0, x)
    mx = tl.maximum(x, tri)
    y = (mx * sf).to(x.dtype)
    tl.store(OUT + (r * T_H * T_W).to(tl.int64) + offs, y, mask=m2)


def _ceil_div(a, b):
    return (a + b - 1) // b


class ModelNew(nn.Module):
    def __init__(self, in_channels, scaling_factor):
        super().__init__()
        self.in_channels = in_channels
        self.scaling_factor = scaling_factor

    def forward(self, x):
        if x.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            return torch.maximum(x, torch.tril(x)) * self.scaling_factor
        x = x.contiguous()
        shp = x.shape
        x4 = x.reshape(-1, shp[-2], shp[-1])
        M, H, W = x4.shape
        sf = float(self.scaling_factor)

        BH = 32
        BW = 32
        while (BH * BW) < 4096 and BH < H and BW < W:
            if BH <= BW:
                BH = min(2 * BH, H)
            else:
                BW = min(2 * BW, W)
        BH = min(BH, H)
        BW = min(BW, W)
        TH = _ceil_div(H, BH)
        TW = _ceil_div(W, BW)
        rows = M * TH * TW

        out4 = torch.empty_like(x4)
        _tril_max_scale_tile[(rows,)](
            x4, out4, H, W, sf,
            BH=BH, BW=BW, T_H=BH, T_W=BW,
            num_warps=4,
        )
        return out4.reshape(shp)


if __name__ == "__main__":
    torch.manual_seed(0)
    import sys
    sys.path.insert(0, "/workspace/var/runs/qwen38-27b-cudallm-formal-h2-knee05-20261209T1020+0800/episodes/cudallm_level1_tril_maximum-3d930330dc9b43f190903d627cc23851")
    from reference import Model, batch_size, in_channels, height, width, scaling_factor
    x = torch.randn(batch_size, in_channels, height, width)
    a = Model(in_channels, scaling_factor)(x)
    b = ModelNew(in_channels, scaling_factor)(x)
    print("max abs err", (a - b).abs().max().item())
    print("allclose", torch.allclose(a, b, rtol=1e-5, atol=1e-6))
