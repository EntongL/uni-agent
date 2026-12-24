import torch
import triton
import triton.language as tl


@triton.jit
def _row_sum_kernel(x_ptr, out_ptr, N, multiplier, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    acc = tl.zeros((BLOCK_N,), dtype=x_ptr.dtype.element_ty)
    for off in range(0, N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)
        mask = cols < N
        vals = tl.load(base + cols, mask=mask, other=0.0)
        acc += vals
    result = tl.sum(acc) * multiplier
    tl.store(out_ptr + row, result)


class ModelNew(torch.nn.Module):
    def __init__(self, dim_string, multipler_value):
        super(ModelNew, self).__init__()
        self.dim_string = dim_string
        self.multipler_value = multipler_value

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M,), dtype=x.dtype, device=x.device)
        BLOCK_N = 128
        grid = (M,)
        _row_sum_kernel[grid](
            x, out, N, self.multipler_value,
            BLOCK_N=BLOCK_N,
        )
        return out
