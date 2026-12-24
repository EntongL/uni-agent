import torch
import triton
import triton.language as tl


@triton.jit
def _floor_stack_kernel(X, Out, D, BLOCK: tl.constexpr):
    n = tl.program_id(0)
    x = tl.load(X + n)
    y = tl.floor(x)
    offs = tl.arange(0, BLOCK)
    mask = offs < D
    tl.store(Out + n * D + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim_size):
        super(ModelNew, self).__init__()
        self.dim_size = dim_size

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        D = self.dim_size
        out = torch.empty((N, D), dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(D)
        grid = (N,)
        _floor_stack_kernel[grid](x, out, D, BLOCK=BLOCK)
        return out
