import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_stack_sigmoid_kernel(X, Y, Out, M, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    total = tl.num_programs(0) * BLOCK_SIZE
    mask = offs < total

    i = offs // M
    j = offs % M

    xv = tl.load(X + i, mask=mask, other=0.0)
    yv = tl.load(Y + j, mask=mask, other=0.0)

    xv = 1.0 / (1.0 + tl.exp(-xv))
    yv = 1.0 / (1.0 + tl.exp(-yv))

    out_ptrs = Out + offs * 2
    tl.store(out_ptrs, xv, mask=mask)
    tl.store(out_ptrs + 1, yv, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_size, out_size):
        super(ModelNew, self).__init__()
        self.in_size = in_size
        self.out_size = out_size

    def forward(self, x, y):
        N = x.size(0)
        M = y.size(0)
        total = N * M
        out = torch.empty((total, 2), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 64
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _meshgrid_stack_sigmoid_kernel[grid](x, y, out, M, BLOCK_SIZE=BLOCK_SIZE)
        return out
