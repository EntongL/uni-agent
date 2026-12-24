import torch
import triton
import triton.language as tl


@triton.jit
def _floor_stack_kernel(X, Out, N, D, BLOCK: tl.constexpr):
    # Output layout: shape (1, D, N), contiguous. out[d, n] = floor(x[n]).
    # Grid of N programs; each program handles one column n across all D rows.
    n = tl.program_id(0)
    if n < N:
        v = tl.floor(tl.load(X + n))
        base = Out + n  # row d starts at d * N
        for d in range(D):
            tl.store(base + d * N, v)


class ModelNew(torch.nn.Module):
    def __init__(self, dim_size):
        super(ModelNew, self).__init__()
        self.dim_size = dim_size

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        D = self.dim_size
        out = torch.empty((1, D, N), device=x.device, dtype=x.dtype)
        _floor_stack_kernel[(N,)](x, out, N, D, BLOCK=128)
        return out
