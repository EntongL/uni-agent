import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_add_kernel(X, OUT, N,
                     c0, c1, c2, c3, c4,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # tanh via exp
    ex = tl.exp(2.0 * x)
    t = (ex - 1.0) / (ex + 1.0)
    t = t + c0 + c1 + c2 + c3 + c4
    tl.store(OUT + offs, t, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.param_list = nn.ParameterList([nn.Parameter(torch.randn(1)) for _ in range(5)])

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        p = self.param_list
        c0 = p[0].item()
        c1 = p[1].item()
        c2 = p[2].item()
        c3 = p[3].item()
        c4 = p[4].item()
        _tanh_add_kernel[grid](x, out, N, c0, c1, c2, c3, c4, BLOCK_SIZE=BLOCK_SIZE)
        return out
