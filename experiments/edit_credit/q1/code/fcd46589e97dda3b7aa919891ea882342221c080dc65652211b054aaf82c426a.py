import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_eq_mask_kernel(x_ptr, out_ptr, N, threshold, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    offs0 = pid * BLOCK_SIZE
    for base in tl.range(offs0, N, nprog * BLOCK_SIZE):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(x_ptr + offs, mask=mask)
        eq = (x == threshold).to(tl.float32)
        silu = x * tl.sigmoid(x)
        res = silu * eq
        tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (256,)
        _silu_eq_mask_kernel[grid](x, out, N, self.threshold, BLOCK_SIZE=BLOCK_SIZE)
        return out
