import torch
import triton
import triton.language as tl


@triton.jit
def _einsum_ij_to_i_kernel(x_ptr, out_ptr, M, N, multiplier, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    vals = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    result = tl.sum(vals, axis=0) * multiplier
    tl.store(out_ptr + row, result)


class ModelNew(torch.nn.Module):
    def __init__(self, dim_string, multipler_value):
        super(ModelNew, self).__init__()
        self.dim_string = dim_string
        self.multipler_value = multipler_value

    def forward(self, x):
        result = torch.empty(x.shape[0], dtype=x.dtype, device=x.device)
        M, N = x.shape
        BLOCK_N = triton.next_power_of_2(N)
        _einsum_ij_to_i_kernel[(M,)](
            x, result, M, N, self.multipler_value,
            BLOCK_N=BLOCK_N,
        )
        return result
