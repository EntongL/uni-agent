import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_prod_xor_kernel(X, OTHER, OUT, C, H, W,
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
    a = acc.to(tl.int64)
    b = tl.load(OTHER + idx).to(tl.int64)
    res = a ^ b
    tl.store(OUT + r * (H * W) + idx, res.to(tl.float32))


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
        BLOCK_H = 16
        BLOCK_W = 16
        num_bh = H // BLOCK_H
        num_bw = W // BLOCK_W
        out = torch.empty((R, H, W), device=x.device, dtype=torch.float32)
        # other shape (1, H, W) -> flatten to (H*W,)
        other_flat = self.other.reshape(-1)
        _fused_prod_xor_kernel[(R, num_bh, num_bw)](
            x, other_flat, out, C, H, W,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return out
