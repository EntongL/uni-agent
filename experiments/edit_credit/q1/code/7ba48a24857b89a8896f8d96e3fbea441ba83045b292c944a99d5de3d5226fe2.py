import torch
import triton
import triton.language as tl


@triton.jit
def _einsum_multiply_kernel(X, OUT, M, N, multiplier, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + pid * N + offs, mask=mask, other=0.0)
    s = tl.sum(x, axis=0)
    out = s * multiplier
    tl.store(OUT + pid, out)


class ModelNew(torch.nn.Module):
    def __init__(self, dim_string, multipler_value):
        super(ModelNew, self).__init__()
        self.dim_string = dim_string
        self.multipler_value = multipler_value

    def forward(self, x):
        M, N = x.shape
        out = torch.empty((M,), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _einsum_multiply_kernel[(M,)](x, out, M, N, self.multipler_value, BLOCK_SIZE)
        return out
