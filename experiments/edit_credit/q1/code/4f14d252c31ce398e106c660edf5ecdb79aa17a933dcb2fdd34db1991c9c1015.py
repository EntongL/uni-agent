import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumprod_dim0_kernel(X, Y, M, N, BLOCK_N: tl.constexpr):
    # Each program handles a contiguous block of columns (dim 1).
    # Cumulative product is taken along dim 0 (rows), which is sequential,
    # so we loop over rows in program order maintaining a running product.
    pid = tl.program_id(0)
    cols = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = cols < N

    # running product starts at multiplicative identity
    prod = tl.full((BLOCK_N,), 1, dtype=X.dtype.element_ty)

    for i in tl.range(M):
        xval = tl.load(X + i * N + cols, mask=mask)
        prod = prod * xval
        tl.store(Y + i * N + cols, prod, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1] if x.dim() > 1 else 1
        if x.dim() == 1:
            M = x.shape[0]
            N = 1
            x2 = x.view(M, 1)
        else:
            x2 = x

        y = torch.empty_like(x2)

        BLOCK_N = 32
        # choose block size that divides nicely but keep grid small and valid
        while BLOCK_N > N and BLOCK_N > 1:
            BLOCK_N //= 2
        if BLOCK_N < 1:
            BLOCK_N = 1
        # ensure BLOCK_N is a power of two >= 1 and <= next_pow2(N)
        n_blocks = triton.cdiv(N, BLOCK_N)
        grid = (n_blocks,)

        _cumprod_dim0_kernel[grid](x2, y, M, N, BLOCK_N=BLOCK_N)

        if x.dim() == 1:
            y = y.view(M)
        return y


def get_inputs():
    return [torch.randn(10, 5)]


def get_init_inputs():
    return []
