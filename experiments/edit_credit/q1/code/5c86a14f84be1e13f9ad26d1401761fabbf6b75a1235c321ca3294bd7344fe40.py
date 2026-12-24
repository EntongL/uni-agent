import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, Out,
                     M, N, P,
                     BN: tl.constexpr, BK: tl.constexpr,
                     Q):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)

    # x shape (M, N, P, Q) contiguous; reduce over dim1 (size N) -> (M, P, Q).
    # element (m, n, p, q) lives at ((m*N + n)*P + p)*Q + q.
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_p = pid_k * BK + tl.arange(0, BK)

    base = (pid_m * N + offs_n[:, None]) * (P * Q) + offs_p[None, :] * Q
    mval = tl.full([BN, BK], float("-inf"), dtype=tl.float32)
    for m in range(M):
        tile = tl.load(X + base + m * (N * P * Q))
        mval = tl.maximum(mval, tile)
    res = tl.log2(mval)

    out_base = (pid_m * P + offs_p[None, :]) * Q + offs_n[:, None] * Q
    tl.store(Out + out_base, res)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        M, N, P, Q = x.shape
        x = x.contiguous()
        red = torch.empty((M, 1, P, Q), dtype=x.dtype, device=x.device)

        BN = 16
        BK = 32
        grid = (M, P // BK, Q // BN)
        _max_log2_kernel[grid](x, red, M, N, P, BN=BN, BK=BK, Q=Q)
        return red.expand(M, N, P, Q).contiguous()
