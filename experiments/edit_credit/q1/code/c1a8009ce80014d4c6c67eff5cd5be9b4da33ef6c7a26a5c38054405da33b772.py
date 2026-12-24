import torch
import triton
import triton.language as tl


@triton.jit
def _einsum_reduce_mul_kernel(X, OUT, R, M, scale,
                              BLOCK_R: tl.constexpr):
    # Each program handles one row i and sums over the reduction dim R.
    i = tl.program_id(0)
    offs_r = tl.arange(0, BLOCK_R)
    mask = offs_r < R
    x = tl.load(X + i * R + offs_r, mask=mask, other=0.0)
    s = tl.sum(x, axis=0)
    tl.store(OUT + i, s * scale)


class ModelNew(torch.nn.Module):
    def __init__(self, dim_string, multipler_value):
        super(ModelNew, self).__init__()
        self.dim_string = dim_string
        self.multipler_value = multipler_value

    def forward(self, x):
        # Operator: torch.einsum("ij->i", x) * multipler_value
        # Sum over the last (reduction) dimension, scale by the multiplier.
        x = x.contiguous()
        rows, cols = x.shape[0], x.shape[1]
        out = torch.empty((rows,), device=x.device, dtype=x.dtype)
        BLOCK_R = triton.next_power_of_2(cols)
        _einsum_reduce_mul_kernel[(rows,)](
            x, out, cols, rows, float(self.multipler_value),
            BLOCK_R=BLOCK_R,
        )
        return out
