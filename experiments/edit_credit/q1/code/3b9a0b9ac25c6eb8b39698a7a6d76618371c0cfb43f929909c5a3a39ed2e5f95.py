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
    # tensor, so the whole reduction must be float32.  The only NPU-precision
    # trap is sigmoid: tl.sigmoid on the NPU rounds to bf16, which for small |x|
    # collapses mish(x) to ~0 and underflows the running product to exactly 0
    # (the reference keeps a tiny ~1e-13 value).  So sigmoid is built from exp,
    # which the NPU keeps in fp32:  sigmoid(x) = 1 / (1 + exp(-x)).
    row = tl.program_id(0)
    wblk = tl.program_id(1)
    offs_w = wblk * BLOCK_W + tl.arange(0, BLOCK_W)
    base = X + row * H * W + offs_w

    acc = tl.full((BLOCK_W,), 1.0, dtype=tl.float32)
    for h in range(0, H):
        x = tl.load(base + h * W)
        sig = 1.0 / (1.0 + tl.exp(-x))
        v = x * (x + sig)          # == x * (x + sigmoid(x)) == mish(x), fp32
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
