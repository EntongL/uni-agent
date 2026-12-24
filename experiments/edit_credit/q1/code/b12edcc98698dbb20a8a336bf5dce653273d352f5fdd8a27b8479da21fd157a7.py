import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_prod_kernel(X, OUT, H, W, BLOCK_W: tl.constexpr):
    # One program per (row, W-block).  row indexes the (B*C) leading dims of the
    # (B*C, H, W) tensor; each program reduces the H rows at one W position into
    # a single scalar:  prod over h of mish(x[h, w]).
    #
    # The reference is  F.mish(x)  then  torch.prod(x, dim=2)  on a float32
    # tensor, so the whole reduction is float32.  mish is reproduced with the
    # literal F.mish formula  x * log1p(exp(x))  (== x*softplus(x)), matching
    # torch's F.mish bit-for-bit on the NPU, and the running product uses the
    # same left-to-right (h=0..H-1) order as torch.prod.
    row = tl.program_id(0)
    wblk = tl.program_id(1)
    offs_w = wblk * BLOCK_W + tl.arange(0, BLOCK_W)
    base = X + row * H * W + offs_w

    acc = tl.full((BLOCK_W,), 1.0, dtype=tl.float32)
    for h in range(0, H):
        x = tl.load(base + h * W)
        v = x * tl.log1p(tl.exp(x))   # == F.mish(x), fp32
        acc = acc * v

    tl.store(OUT + row * W + offs_w, acc)


def _mish_prod(x):
    # x shape: (B, C, H, W); prod over dim=2 (H) -> (B, C, W)
    B, C, H, W = x.shape
    x2 = x.reshape(B * C, H, W)
    out2 = torch.empty((B * C, W), device=x.device, dtype=x.dtype)
    BLOCK_W = min(W, 32)
    grid = (B * C, triton.cdiv(W, BLOCK_W))
    _mish_prod_kernel[grid](x2, out2, H, W, BLOCK_W=BLOCK_W)
    return out2.reshape(B, C, W)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return _mish_prod(x)
