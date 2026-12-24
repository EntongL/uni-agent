import torch
import triton
import triton.language as tl


@triton.jit
def _amax_masked_fill_kernel(X, OUT, C, H, W, mask_value, max_value, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)
    base = (b * C + c) * (H * W)
    n = H * W

    # Pass 1: compute amax over (H, W) for this (b, c)
    acc = float('-inf')
    for start in range(0, n, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n
        vals = tl.load(X + base + offs, mask=mask, other=float('-inf'))
        acc = tl.maximum(acc, tl.max(vals))

    threshold = acc * max_value

    # Pass 2: masked fill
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
        out = torch.empty_like(x)

        _amax_masked_fill_kernel[(B, C)](
            x, out, C, H, W,
            self.mask_value, self.max_value, BLOCK=1024,
            num_warps=4,
        )
        return out
