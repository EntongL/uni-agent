import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_square_kernel(
    X, Y, C,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    M, N, K,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    # x: [B, M, K]  y: [B, K, N]  c: [B, M, N]
    xb = X + b * M * K
    yb = Y + b * K * N
    cb = C + b * M * N

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for k in range(0, K, BK):
        offs_k = k + tl.arange(0, BK)
        x_ptrs = xb + offs_m[:, None] * K + offs_k[None, :]
        y_ptrs = yb + offs_k[:, None] * N + offs_n[None, :]
        a = tl.load(x_ptrs)
        bmat = tl.load(y_ptrs)
        acc += tl.dot(a, bmat)

    acc = acc * acc

    c_ptrs = cb + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc)


def _next_pow2(n):
    n = int(n)
    p = 16
    while p < n:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x, y):
        B, M, K = x.shape
        N = y.shape[2]
        dtype = x.dtype

        c = torch.empty((B, M, N), device=x.device, dtype=dtype)

        BM = _next_pow2(M)
        BN = _next_pow2(N)
        BK = _next_pow2(K)

        grid = (M // BM, N // BN, B)
        _bmm_square_kernel[grid](x, y, c, BM=BM, BN=BN, BK=BK, M=M, N=N, K=K)
        return c
