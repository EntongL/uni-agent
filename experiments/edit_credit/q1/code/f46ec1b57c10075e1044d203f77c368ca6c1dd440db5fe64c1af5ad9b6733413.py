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

    # element-0 offset of this 2D tile within the [H, W] slice (int64 scalar base).
    tile_h0 = ph * BH
    tile_w0 = pw * BW
    base = (b * C + c) * H * W + tile_h0 * W + tile_w0
    base = base.to(tl.int64)

    r = tl.arange(0, BH)  # tile-relative row (local), 0..BH-1
    cc = tl.arange(0, BW)  # tile-relative col (local), 0..BW-1

    # contiguous row-major tile pointer block; no out-of-bounds for H=W=64, BH=BW=16
    ptrs = base + r[:, None] * W + cc[None, :]

    # element-wise ReLU
    vals = tl.load(ptrs)
    vals = tl.maximum(vals, 0.0)

    # global h >= w lower-triangular mask (torch.tril, diagonal=0 on last two dims)
    gh = tile_h0 + r
    gc = tile_w0 + cc
    keep = (gh[:, None] >= gc[None, :])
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
