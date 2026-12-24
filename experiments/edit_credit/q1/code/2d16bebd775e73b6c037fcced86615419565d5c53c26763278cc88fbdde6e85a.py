import torch
import triton
import triton.language as tl


@triton.jit
def _triu_kernel(X, Out, N, BLOCK: tl.constexpr):
    total = N * N
    base = tl.program_id(0)
    nprog = tl.num_programs(0)
    for off in range(base, total, nprog):
        idx = off
        r = idx // N
        c = idx - r * N
        v = tl.load(X + idx)
        o = tl.where(r >= c, v, 0.0)
        tl.store(Out + idx, o)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim=None, einsum_equation=None):
        super().__init__()
        self.input_dim = input_dim
        self.einsum_equation = einsum_equation

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        m, n = x.shape
        grid = (256,)
        _triu_kernel[grid](x, out, n, BLOCK=32)
        return out
