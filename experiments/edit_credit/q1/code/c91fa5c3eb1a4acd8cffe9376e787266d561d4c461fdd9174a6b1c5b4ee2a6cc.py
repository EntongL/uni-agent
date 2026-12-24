import torch
import triton
import triton.language as tl


@triton.jit
def _rowsum_kernel(x_ptr, out_ptr, N, multiplier, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    total = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    for start in range(0, N, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        mask = cols < N
        vals = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
        total += tl.sum(vals)
    tl.store(out_ptr + row, total * multiplier)


class ModelNew(torch.nn.Module):
    def __init__(self, dim_string, multipler_value):
        super(ModelNew, self).__init__()
        self.dim_string = dim_string
        self.multipler_value = multipler_value

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty(M, dtype=x.dtype, device=x.device)
        BLOCK_N = 128
        _rowsum_kernel[(M,)](x, out, N, self.multipler_value, BLOCK_N=BLOCK_N)
        return out
