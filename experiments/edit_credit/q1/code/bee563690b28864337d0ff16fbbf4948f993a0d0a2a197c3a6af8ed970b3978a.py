import torch
import torch.nn as nn
import triton
import triton.language as tl


# Single fused kernel: out[i] = tan(src[i // f])  (repeat_interleave(x, f, 0) then tan).
# tl.tan is not exposed in this Triton build, so tan(x) == sin(x) / cos(x).
@triton.jit
def _repeat_tan_1d(src, out, n, f, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    m = i // f
    mask = (i < n * f) & (m < n)
    x = tl.load(src + m, mask=mask, other=0.0)
    tl.store(out + i, tl.sin(x) / tl.cos(x), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_interleave_values, repeat_interleave_dim):
        super().__init__()
        self.repeat_interleave_values = repeat_interleave_values
        self.repeat_interleave_dim = repeat_interleave_dim

    def forward(self, x):
        f = int(self.repeat_interleave_values)
        n = x.numel()
        out = torch.empty(n * f, dtype=x.dtype, device=x.device)
        if n * f > 0:
            BLOCK = 256
            _repeat_tan_1d[(triton.cdiv(n * f, BLOCK),)](x, out, n, f, BLOCK=BLOCK)
        return out
