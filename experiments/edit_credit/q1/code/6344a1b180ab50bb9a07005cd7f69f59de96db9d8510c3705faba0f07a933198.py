import torch
import triton
import triton.language as tl


@triton.jit
def _acos_clip_kernel(X, Out, MIN_VAL, MAX_VAL, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    vals = tl.load(X + offs, mask=mask)
    vals = tl.math.acos(vals)
    vals = tl.minimum(vals, MAX_VAL)
    vals = tl.maximum(vals, MIN_VAL)
    tl.store(Out + offs, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, min_value, max_value):
        super(ModelNew, self).__init__()
        self.min_value = min_value
        self.max_value = max_value

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _acos_clip_kernel[grid](x, out, self.min_value, self.max_value, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
