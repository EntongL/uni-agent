import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_kernel(X, OUT, C, H, W,
                 BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    r = tl.program_id(0)
    bh = tl.program_id(1)
    bw = tl.program_id(2)
    base = X + r * (C * H * W)
    offs_h = bh * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = bw * BLOCK_W + tl.arange(0, BLOCK_W)
    # spatial index within (H, W)
    idx = offs_h[:, None] * W + offs_w[None, :]
    acc = tl.full((BLOCK_H, BLOCK_W), 1.0, dtype=tl.float32)
    for c in range(C):
        ptrs = base + c * (H * W) + idx
        val = tl.load(ptrs)
        acc = acc * val
    # float -> int64 truncation toward zero, matching torch .type(int64)
    oint = acc.to(tl.int64)
    tl.store(OUT + r * (H * W) + idx, oint)


@triton.jit
def _fused_kernel(PI, OTHER, OUT, HW, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    tile = tl.program_id(1)
    sidx = tile * BLOCK + tl.arange(0, BLOCK)
    mask = sidx < HW
    a = tl.load(PI + r * HW + sidx, mask=mask, other=0)
    b = tl.load(OTHER + sidx, mask=mask, other=0).to(tl.int64)
    res = a ^ b
    tl.store(OUT + r * HW + sidx, res.to(tl.float32), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        x = x.contiguous()
        R = x.shape[0]
        C = x.shape[1]
        H = x.shape[-2]
        W = x.shape[-1]
        HW = H * W
        BLOCK_H = 16
        BLOCK_W = 16
        num_bh = H // BLOCK_H
        num_bw = W // BLOCK_W
        pi = torch.empty((R, H, W), device=x.device, dtype=torch.int64)
        _prod_kernel[(R, num_bh, num_bw)](x, pi, C, H, W,
                                          BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        # other shape (1, H, W) -> flatten to (HW,)
        other_flat = self.other.reshape(-1)  # (HW,)
        out = torch.empty((R, H, W), device=x.device, dtype=torch.float32)
        BLOCK = 256
        num_tile = triton.cdiv(HW, BLOCK)
        _fused_kernel[(R, num_tile)](pi, other_flat, out, HW, BLOCK=BLOCK)
        return out
