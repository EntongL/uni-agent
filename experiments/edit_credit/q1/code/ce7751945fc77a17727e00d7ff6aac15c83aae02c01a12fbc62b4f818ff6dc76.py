import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_square_kernel(X, Y, Out,
                        B, M, N, K,
                        BM: tl.constexpr,
                        BN: tl.constexpr,
                        BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    mm = rm < M
    nn = rn < N

    x_base = X + pid_b.to(tl.int64) * M * K
    y_base = Y + pid_b.to(tl.int64) * K * N
    o_base = Out + pid_b.to(tl.int64) * M * N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        kmask = (k0 + rk) < K
        xp = x_base + rm[:, None].to(tl.int64) * K + (k0 + rk)[None, :]
        yp = y_base + (k0 + rk)[:, None].to(tl.int64) * N + rn[None, :]

        a = tl.load(xp, mask=mm[:, None] & kmask[None, :], other=0.0)
        b = tl.load(yp, mask=kmask[:, None] & nn[None, :], other=0.0)

        a32 = a.to(tl.float32)
        b32 = b.to(tl.float32)
        acc += tl.sum(a32[:, :, None] * b32[None, :, :], axis=1)

    acc = acc * acc
    acc = acc.to(Out.dtype.element_ty)

    op = o_base + rm[:, None].to(tl.int64) * N + rn[None, :]
    tl.store(op, acc, mask=mm[:, None] & nn[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x, y):
        B, M, K = x.shape
        _, K2, N = y.shape
        out = torch.empty((B, M, N), device=x.device, dtype=x.dtype)
        if B * M * N == 0:
            return out

        # 32x32 output tiles (grid tiles over M and N) with a 32-wide k-tile.
        # The k-tile equals the max K for this operator (square GEMM, K<=32),
        # so the reduction runs in a single masked k-iteration here.
        BM = 32
        BN = 32
        BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_square_kernel[grid](
            x, y, out,
            B, M, N, K,
            BM=BM, BN=BN, BK=BK,
            num_warps=4,
        )
        return out
