import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_tanh_kernel(x_ptr, out_ptr, H, W, BLOCK: tl.constexpr):
    # x shape: (batch, 1, H, W) -> treat as (batch, H*W)
    b = tl.program_id(0)
    total = H * W
    base = x_ptr + b * total
    best_val = float('-inf')
    best_idx = 0
    for start in range(0, total, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total
        vals = tl.load(base + offs, mask=mask, other=float('-inf'))
        block_max = tl.max(vals)
        if block_max > best_val:
            eq = (vals == block_max) & mask
            first = tl.min(tl.where(eq, offs, total))
            best_val = block_max
            best_idx = first
    result = tl.math.tanh(best_idx.to(tl.float32))
    tl.store(out_ptr + b, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        h = x.shape[2]
        w = x.shape[3]
        out = torch.empty((batch, 1, 1), device=x.device, dtype=torch.float32)
        BLOCK = 1024
        grid = (batch,)
        _argmax_tanh_kernel[grid](x, out, h, w, BLOCK=BLOCK)
        return out
