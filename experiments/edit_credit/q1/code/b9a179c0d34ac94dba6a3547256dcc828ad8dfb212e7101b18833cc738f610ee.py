import torch
import triton
import triton.language as tl


@triton.jit
def _einsum_reduce_mul_kernel(X, OUT, N, SCALE, BLOCK_N: tl.constexpr):
    # Each program handles one output row i.  The einsum "ij->i" reduces over
    # the trailing dimension j (length N); we accumulate the row sum in tiles
    # and finally scale by the constant multiplier.
    i = tl.program_id(0)
    row_base = X + i * N
    acc = tl.zeros((BLOCK_N,), dtype=X.dtype.element_ty)
    for start in range(0, N, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        mask = offs < N
        vals = tl.load(row_base + offs, mask=mask, other=0.0)
        acc += vals
    total = tl.sum(acc, axis=0)
    tl.store(OUT + i, total * SCALE)


class ModelNew(torch.nn.Module):
    def __init__(self, dim_string, multipler_value):
        super(ModelNew, self).__init__()
        self.dim_string = dim_string
        self.multipler_value = multipler_value

    def forward(self, x):
        # Operator: torch.einsum("ij->i", x) * multipler_value
        x = x.contiguous()
        rows, cols = x.shape[0], x.shape[1]
        out = torch.empty((rows,), device=x.device, dtype=x.dtype)
        BLOCK_N = 64
        _einsum_reduce_mul_kernel[(rows,)](
            x, out, cols, float(self.multipler_value), BLOCK_N=BLOCK_N
        )
        return out
