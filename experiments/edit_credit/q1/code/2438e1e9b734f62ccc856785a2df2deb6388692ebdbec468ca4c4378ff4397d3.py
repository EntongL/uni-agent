import torch
import triton
import triton.language as tl


@triton.jit
def _einsum_reduce_mul_kernel(X, OUT, N, M, MULT,
                              BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr):
    # Each program handles one row (reduction index i) and loops over columns (j).
    i = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, BLOCK_M)

    acc = tl.zeros((BLOCK_N,), dtype=X.dtype.element_ty)
    for m0 in range(0, M, BLOCK_M):
        mask_n = offs_n < N
        mask_m = (m0 + offs_m) < M
        ptr = X + (i * M) + (m0 + offs_m)[None, :] + offs_n[:, None]
        tile = tl.load(ptr, mask=mask_n[:, None] & mask_m[None, :], other=0.0)
        acc += tl.sum(tile, axis=1)

    acc = acc * MULT
    mask_n = offs_n < N
    tl.store(OUT + i * N + offs_n, acc, mask=mask_n)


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

        BLOCK_N = 64
        BLOCK_M = 64
        grid = (N,)
        _einsum_reduce_mul_kernel[grid](x, out, N, M, MULT,
                                        BLOCK_N=BLOCK_N, BLOCK_M=BLOCK_M)
        return out
