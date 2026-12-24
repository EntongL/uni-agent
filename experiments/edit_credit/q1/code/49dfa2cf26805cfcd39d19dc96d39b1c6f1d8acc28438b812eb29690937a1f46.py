import torch
import triton
import triton.language as tl


@triton.jit
def _tril_kernel(x_ptr, out_ptr, M, N, BLOCK: tl.constexpr):
    # x/out are (..., M, N) contiguous; tril on last two dims
    row = tl.program_id(0)
    plane = row // M
    r = row % M
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    base = plane * M * N
    vals = tl.load(x_ptr + base + r * N + cols, mask=mask, other=0.0)
    keep = cols <= r
    vals = tl.where(keep, vals, 0.0)
    tl.store(out_ptr + base + r * N + cols, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        N = shape[-1]
        M = shape[-2]
        total = 1
        for s in shape[:-2]:
            total *= s
        out = torch.empty_like(x)
        grid = (total * M,)
        _tril_kernel[grid](x, out, M, N, BLOCK=N)
        return tuple(out.unbind(dim=1))
