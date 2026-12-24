import torch
import triton
import triton.language as tl


@triton.jit
def _einsum_reduce_mul_kernel(
    X,
    Out,
    M,
    N,
    multiplier,
    BLOCK_SIZE: tl.constexpr,
):
    """Compute out[i] = multiplier * sum_j x[i, j].

    X is a 2D tensor of shape (M, N); Out has shape (M,).
    Each program handles one row and loads the whole row in a
    single masked vector load, then reduces over the columns.
    """
    row = tl.program_id(0)
    x_row = X + row * N

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    vals = tl.load(x_row + offs, mask=mask, other=0.0)
    row_sum = tl.sum(vals, axis=0)

    out_val = row_sum * multiplier
    tl.store(Out + row, out_val)


class ModelNew(torch.nn.Module):
    def __init__(self, dim_string, multipler_value):
        super(ModelNew, self).__init__()
        self.dim_string = dim_string
        self.multipler_value = multipler_value

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M,), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _einsum_reduce_mul_kernel[(M,)](
            x,
            out,
            M,
            N,
            self.multipler_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
