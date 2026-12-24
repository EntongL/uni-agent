import torch
import triton
import triton.language as tl


@triton.jit
def _floor_stack_kernel(X, Out, N, D, BLOCK: tl.constexpr):
    # out has logical shape (1, D, N) from torch.stack([x]*D, dim=1) on 1-D x.
    # Golden layout is column-major: out[d * N + n] = floor(x[n]).
    n = tl.program_id(0)
    x = tl.floor(tl.load(X + n))
    for d in range(D):
        tl.store(Out + d * N + n, x)


class ModelNew(torch.nn.Module):
    def __init__(self, dim_size):
        super(ModelNew, self).__init__()
        self.dim_size = dim_size

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        D = self.dim_size
        out = torch.empty((D, N), device=x.device, dtype=x.dtype)
        _floor_stack_kernel[(N,)](x, out, N, D, BLOCK=1)
        return out
