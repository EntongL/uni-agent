import torch
import triton
import triton.language as tl


@triton.jit
def _amax_kernel(X, MAX, C, BLOCK_C: tl.constexpr):
    # X: [B, C, H, W] contiguous. C is small (==1). Compute amax over (C,H,W) per batch.
    b = tl.program_id(0)
    base = X + b * C
    c = tl.program_id(1)
    offs = c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = offs < C
    vals = tl.load(base + offs, mask=mask, other=float('-inf'))
    tl.store(MAX + b * C + offs, vals, mask=mask)


@triton.jit
def _amax_full_kernel(X, OUT, C, H, W, BLOCK: tl.constexpr):
    # OUT: [B, C, H, W] holds the amax over (H,W) for each (b,c)
    b = tl.program_id(0)
    c = tl.program_id(1)
    base = X + (b * C + c) * (H * W)
    n = H * W
    acc = float('-inf')
    for start in range(0, n, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n
        vals = tl.load(base + offs, mask=mask, other=float('-inf'))
        acc = tl.maximum(acc, tl.max(vals))
    tl.store(OUT + (b * C + c) * (H * W), acc)


@triton.jit
def _amax_hw_kernel(X, OUT, C, H, W, BLOCK: tl.constexpr):
    # OUT: [B, C] amax over (H,W)
    b = tl.program_id(0)
    c = tl.program_id(1)
    base = X + (b * C + c) * (H * W)
    n = H * W
    acc = float('-inf')
    for start in range(0, n, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n
        vals = tl.load(base + offs, mask=mask, other=float('-inf'))
        acc = tl.maximum(acc, tl.max(vals))
    tl.store(OUT + b * C + c, acc)


@triton.jit
def _masked_fill_kernel(X, MAXHW, OUT, C, H, W, mask_value, max_value, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)
    maxv = tl.load(MAXHW + b * C + c)
    threshold = maxv * max_value
    base = (b * C + c) * (H * W)
    n = H * W
    for start in range(0, n, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n
        vals = tl.load(X + base + offs, mask=mask, other=0.0)
        res = tl.where(vals > threshold, mask_value, vals)
        tl.store(OUT + base + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, mask_value, max_value):
        super().__init__()
        self.input_dim = input_dim
        self.mask_value = mask_value
        self.max_value = max_value

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        dev = x.device
        out = torch.empty_like(x)
        max_hw = torch.empty((B, C), device=dev, dtype=x.dtype)

        _amax_hw_kernel[(B, C)](
            x, max_hw, C, H, W, BLOCK=1024,
            num_warps=4,
        )
        _masked_fill_kernel[(B, C)](
            x, max_hw, out, C, H, W,
            self.mask_value, self.max_value, BLOCK=1024,
            num_warps=4,
        )
        return out
