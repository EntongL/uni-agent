import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_cumsum_kernel(
    X,
    Out,
    M,          # original rows (64)
    N,          # original cols (128)
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    # X is (M, N) contiguous row-major: x[i, j], i in [0,M), j in [0,N)
    # out[n, m] = sum_{k in [0, m+1)} x[k, n]
    #
    # Grid: (M // BM, N // BN)
    # program (pid_m, pid_n): block over m rows [m0, m0+BM), n cols [n0, n0+BN)
    # For each n column we need prefix over m.

    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    # tile of X[m, n], shape (BM, BN)
    ptrs = X + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(ptrs)  # (BM, BN)

    # cumsum along axis 0 (the m / output-column dimension)
    xT = tl.trans(x)  # (BN, BM)
    c = tl.cumsum(xT, axis=1)  # (BN, BM)
    c = tl.trans(c)  # (BM, BN)

    # store to out[n, m], out shape (N, M) contiguous
    optrs = Out + offs_n[:, None] * M + offs_m[None, :]
    tl.store(optrs, tl.trans(c))


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape[0], x.shape[1]

        # out[n, m] = sum_{k in [0, m+1)} x[k, n]
        out = torch.empty((N, M), dtype=x.dtype, device=x.device)

        BM = 32
        BN = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _transpose_cumsum_kernel[grid](x, out, M, N, BM=BM, BN=BN)
        return out
