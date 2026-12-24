import torch
import triton
import triton.language as tl


@triton.jit
def _add_dist_kernel(x_ptr, vector_ptr, scalar_ptr, out_ptr, N, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < N
    x = tl.load(x_ptr + off, mask=mask)
    v = tl.load(vector_ptr + off, mask=mask)
    s = tl.load(scalar_ptr)
    diff = (x + v) - s
    result = tl.sqrt(tl.sum(diff * diff))
    tl.store(out_ptr + tl.arange(0, 1), tl.full((1,), result, dtype=x.dtype))


class ModelNew(torch.nn.Module):
    def __init__(self, vector_dim, scalar_value):
        super().__init__()
        self.vector = torch.nn.Parameter(torch.randn(vector_dim))
        self.scalar = torch.nn.Parameter(torch.tensor(scalar_value))

    def forward(self, x):
        out = torch.empty(1, device=x.device, dtype=x.dtype)
        N = x.numel()
        BLOCK = max(16, triton.next_power_of_2(N))
        _add_dist_kernel[(1,)](x, self.vector, self.scalar, out, N, BLOCK=BLOCK)
        return out[0]
