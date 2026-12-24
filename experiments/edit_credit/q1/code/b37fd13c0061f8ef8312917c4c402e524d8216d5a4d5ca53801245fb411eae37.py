import torch
import triton
import triton.language as tl


@triton.jit
def _floor_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    vals = tl.load(x_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, tl.floor(vals), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim_size):
        super(ModelNew, self).__init__()
        self.dim_size = dim_size

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        out = torch.empty_like(x)
        BLOCK = 128
        _floor_kernel[(triton.cdiv(N, BLOCK),)](x, out, N, BLOCK=BLOCK)
        return out
