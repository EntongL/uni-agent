import torch
import triton
import triton.language as tl


@triton.jit
def _floor_stack_kernel(X, Out, N, D, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    n = pid // D
    d = pid % D
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + n * N + offs, mask=mask)
    y = tl.floor(x)
    # output shape (N, D), value at (n, d) = floor(x[n])
    tl.store(Out + n * D + d, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim_size):
        super(ModelNew, self).__init__()
        self.dim_size = dim_size

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        D = self.dim_size
        out = torch.empty((N, D), dtype=x.dtype, device=x.device)
        BLOCK = 256
        grid = (N * D,)
        _floor_stack_kernel[grid](x, out, N, D, BLOCK=BLOCK)
        return out
