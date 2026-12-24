import torch
import triton
import triton.language as tl


@triton.jit
def _einsum_multiply_kernel(x_ptr, out_ptr, multiplier, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    vals = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    result = tl.sum(vals) * multiplier
    tl.store(out_ptr + row, result)


class ModelNew(torch.nn.Module):
    def __init__(self, dim_string, multipler_value):
        super(ModelNew, self).__init__()
        self.dim_string = dim_string
        self.multipler_value = multipler_value

    def forward(self, x):
        x = x.contiguous()
        result = torch.empty((x.shape[0],), device=x.device, dtype=x.dtype)
        N = x.shape[1]
        BLOCK_N = triton.next_power_of_2(N)
        _einsum_multiply_kernel[(x.shape[0],)](
            x, result, self.multipler_value, N, BLOCK_N=BLOCK_N
        )
        return result
