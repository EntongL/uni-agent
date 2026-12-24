import torch
import triton
import triton.language as tl


@triton.jit
def _acos_clamp_min_kernel(X, Out, MIN_VALUE, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    xc = tl.minimum(tl.maximum(x, -1.0), 1.0)
    y = tl.atan2(tl.sqrt(1.0 - xc * xc), xc)
    y = tl.maximum(y, MIN_VALUE)
    tl.store(Out + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, min_value):
        super().__init__()
        self.input_dim = input_dim
        self.min_value = float(min_value)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _acos_clamp_min_kernel[grid](x, out, self.min_value, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
