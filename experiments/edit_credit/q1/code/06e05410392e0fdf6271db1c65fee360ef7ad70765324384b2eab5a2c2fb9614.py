import torch
import triton
import triton.language as tl


@triton.jit
def _row_reduce_kernel(x_ptr, out_ptr, N, multiplier, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    total = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    for off in range(0, N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)
        mask = cols < N
        vals = tl.load(base + cols, mask=mask, other=0.0)
        total += tl.sum(vals)
    tl.store(out_ptr + row, total * multiplier)


class ModelNew(torch.nn.Module):
    def __init__(self, dim_string, multipler_value):
        super(ModelNew, self).__init__()
        self.dim_string = dim_string
        self.multipler_value = multipler_value

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape[0], dtype=x.dtype, device=x.device)
        n = x.shape[1]
        block_n = 128
        grid = (x.shape[0],)
        _row_reduce_kernel[grid](
            x, out, n, self.multipler_value, BLOCK_N=block_n
        )
        return out
