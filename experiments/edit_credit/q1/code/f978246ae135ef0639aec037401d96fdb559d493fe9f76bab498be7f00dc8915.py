import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_shift_kernel(X, Out, MIN_VAL, MAX_VAL, N, BLOCK: tl.constexpr):
    stride = tl.num_programs(0) * BLOCK
    for base in range(0, N, stride):
        offs = base + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(X + offs, mask=mask)
        y = tl.minimum(tl.maximum(x, MIN_VAL), MAX_VAL) - MIN_VAL
        tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, min_value, max_value):
        super().__init__()
        self.min_value = min_value
        self.max_value = max_value

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        grid = (256,)
        _clamp_shift_kernel[grid](
            x, out, self.min_value, self.max_value, n,
            BLOCK=4096,
            num_warps=8,
        )
        return out
