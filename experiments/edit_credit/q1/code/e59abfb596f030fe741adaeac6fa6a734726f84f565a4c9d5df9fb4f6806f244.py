import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_square_kernel(
    X, Y, C,
    B, M, K, N,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    Xb = X + b * M * K
    Yb = Y + b * K * N
    Cb = C + b * M * N

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for _ in range(0, tl.cdiv(K, BK)):
        kmask = rk < K
        x_ptrs = Xb + rm[:, None] * K + rk[None, :]
        y_ptrs = Yb + rk[:, None] * N + rn[None, :]
        a = tl.load(x_ptrs, mask=kmask[None, :], other=0.0)
        bt = tl.load(y_ptrs, mask=kmask[:, None], other=0.0)
        acc += tl.dot(a, bt)
        rk = rk + BK

    acc = acc * acc

    cmask = (rm[:, None] < M) & (rn[None, :] < N)
    c_ptrs = Cb + rm[:, None] * N + rn[None, :]
    tl.store(c_ptrs, acc, mask=cmask)


def _next_pow2(v):
    n = 1
    while n < v:
        n *= 2
    return n


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x, y):
        B, M, K = x.shape
        N = y.shape[2]
        c = torch.empty((B, M, N), dtype=x.dtype, device=x.device)

        BM = _next_pow2(M)
        BN = _next_pow2(N)
        # ensure minimum dot tile sizes of 16 without using min/max builtins
        if BM < 16:
            BM = 16
        if BN < 16:
            BN = 16
        if K <= 16:
            BK = 16
        else:
            BK = _next_pow2(K)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_square_kernel[grid](
            x, y, c,
            B, M, K, N,
            BM=BM, BN=BN, BK=BK,
        )
        return c
