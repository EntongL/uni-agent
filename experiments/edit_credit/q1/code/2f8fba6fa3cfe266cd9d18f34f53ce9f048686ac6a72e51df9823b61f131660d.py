import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_tril_kernel(
    X,
    Out,
    C,
    H,
    W,
    BH: tl.constexpr,
    BW: tl.constexpr,
):
    bc = tl.program_id(0)
    ph = tl.program_id(1)
    pw = tl.program_id(2)
    b = bc // C
    c = bc % C

    base = ((b * C + c) * H + ph) * W + pw
    base = base.to(tl.int64)
    offs_h = (ph + tl.arange(0, BH)).to(tl.int64)
    offs_w = (pw + tl.arange(0, BW)).to(tl.int64)

    ptrs = base + offs_h[:, None] * W + offs_w[None, :]

    # element-wise ReLU
    vals = tl.load(ptrs)
    vals = tl.maximum(vals, 0.0)

    # tril on last two dims: keep h >= w
    keep = offs_h[:, None] >= offs_w[None, :]
    vals = tl.where(keep, vals, 0.0)

    tl.store(ptrs, vals)


def _next_pow2(x: int) -> int:
    p = 1
    while p < x:
        p *= 2
    return p


class ModelNew(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        out = torch.empty_like(x)

        BH = _next_pow2(H)
        BW = _next_pow2(W)
        BH2 = 16 if BH >= 16 else BH
        BW2 = 16 if BW >= 16 else BW

        grid = (B * C, H // BH2, W // BW2)
        _relu_tril_kernel[grid](
            x, out, C, H, W,
            BH=BH2, BW=BW2,
        )
        return out
