import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_shift_kernel(X, Out, MinVal, MaxVal, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    base = pid * BLOCK
    for off in range(0, N - base, num_progs * BLOCK):
        idx = base + off + tl.arange(0, BLOCK)
        mask = idx < N
        x = tl.load(X + idx, mask=mask)
        x = tl.minimum(tl.maximum(x, MinVal), MaxVal)
        x = x - MinVal
        tl.store(Out + idx, x, mask=mask)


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
            BLOCK=1024,
        )
        return out
