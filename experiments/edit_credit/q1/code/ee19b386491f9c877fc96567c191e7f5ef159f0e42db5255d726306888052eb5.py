import torch
import triton
import triton.language as tl


@triton.jit
def _floor_stack_kernel(X, Out, N, D, BLOCK: tl.constexpr):
    # output shape: (1, D, N); out[0, d, n] = floor(x[n]) for all d
    n = tl.program_id(0)
    idx = tl.arange(0, BLOCK)
    mask = idx < N
    f = tl.floor(tl.load(X + idx, mask=mask))
    for d in range(D):
        tl.store(Out + d * N + idx, f, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim_size):
        super(ModelNew, self).__init__()
        self.dim_size = dim_size

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        D = self.dim_size
        out = torch.empty((1, D, N), device=x.device, dtype=x.dtype)
        _floor_stack_kernel[(1,)](x, out, N, D, BLOCK=max(32, triton.next_power_of_2(N)))
        return out
