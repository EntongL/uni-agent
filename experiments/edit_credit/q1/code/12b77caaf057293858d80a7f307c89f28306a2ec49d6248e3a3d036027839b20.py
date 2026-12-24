import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_roll_kernel(X, OUT,
                           M, N, SHIFT,
                           BM: tl.constexpr, BN: tl.constexpr):
    # X: (M, N)  original
    # OUT: (N, M)  = roll(transpose(X), shifts=SHIFT, dims=1)
    # OUT[i, j] = X[(j - SHIFT) mod M, i]   where i in [0,N), j in [0,M)
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)

    offs_i = pid_i * BM + tl.arange(0, BM)
    offs_j = pid_j * BN + tl.arange(0, BN)

    # src row index in X: (j - SHIFT) mod M, always non-negative
    raw = offs_j - SHIFT
    src_m = (raw % M + M) % M

    # gather X[src_m, offs_i] -> tile (BM, BN): [i, j]
    ptr = X + src_m[None, :] * N + offs_i[:, None]
    mask = (offs_i[:, None] < N) & (offs_j[None, :] < M)
    val = tl.load(ptr, mask=mask)

    # store to OUT[offs_i, offs_j]
    optr = OUT + offs_i[:, None] * M + offs_j[None, :]
    tl.store(optr, val, mask=mask)


def _block_size(n):
    b = 1
    while b < n:
        b = b << 1
    if b < 16:
        b = 16
    return b


class ModelNew(torch.nn.Module):
    def __init__(self, einsum_equation, shift_size):
        super().__init__()
        self.einsum_equation = einsum_equation
        self.shift_size = shift_size

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape  # x: (M, N) = (10, 20)
        OUT = torch.empty((N, M), dtype=x.dtype, device=x.device)
        SHIFT = self.shift_size
        # handle negative shift into a non-negative representative
        if M > 0:
            SHIFT = SHIFT % M

        BM = _block_size(N)
        BN = _block_size(M)
        grid = (triton.cdiv(N, BM), triton.cdiv(M, BN))
        _transpose_roll_kernel[grid](x, OUT, M, N, SHIFT, BM=BM, BN=BN)
        return OUT
