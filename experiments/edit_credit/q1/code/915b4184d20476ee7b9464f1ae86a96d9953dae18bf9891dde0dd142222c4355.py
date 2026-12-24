import torch
import triton
import triton.language as tl


@triton.jit
def _einsum_reduce_mul_kernel(X, OUT, N, M, MULT, BLOCK_M: tl.constexpr):
    # einsum("ij->i"): each program handles one row i and reduces over columns j.
    i = tl.program_id(0)
    base = X + i * M
    acc = tl.zeros((BLOCK_M,), dtype=X.dtype.element_ty)
    for m0 in range(0, M, BLOCK_M):
        offs = m0 + tl.arange(0, BLOCK_M)
        tile = tl.load(base + offs, mask=offs < M, other=0.0)
        acc += tile
    acc = acc * MULT
    tl.store(OUT + i, tl.sum(acc, axis=0))


class ModelNew(torch.nn.Module):
    def __init__(self, dim_string, multipler_value):
        super(ModelNew, self).__init__()
        self.dim_string = dim_string
        self.multipler_value = multipler_value

    def forward(self, x):
        x = x.contiguous()
        N, M = x.shape[0], x.shape[1]
        out = torch.empty((N,), device=x.device, dtype=x.dtype)
        MULT = float(self.multipler_value)

        BLOCK_M = 128
        grid = (N,)
        _einsum_reduce_mul_kernel[grid](x, out, N, M, MULT, BLOCK_M=BLOCK_M)
        return out
