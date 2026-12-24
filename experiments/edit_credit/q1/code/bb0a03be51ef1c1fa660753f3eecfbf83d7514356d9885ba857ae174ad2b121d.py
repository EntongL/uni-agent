import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, Out,
                     M, N, P,
                     BN: tl.constexpr, BK: tl.constexpr,
                     Q):
    # x shape (M, N, P, Q) contiguous. Reduce over dim1 (size N) -> (M, P, Q),
    # then broadcast back to the full input shape (M, N, P, Q).
    # element (m, n, p, q) at ((m*N + n)*P + p)*Q + q.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_p = tl.program_id(2)
    pid_q = tl.program_id(3)

    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_q = pid_q * BK + tl.arange(0, BK)

    base = ((pid_m * N + offs_n[:, None]) * P + pid_p) * Q + offs_q[None, :]
    mval = tl.full([BN, BK], float("-inf"), dtype=tl.float32)
    for m in range(M):
        mval = tl.maximum(mval, tl.load(X + base + m * (N * P * Q)))
    res = tl.log2(mval)

    outbase = ((pid_m * N + offs_n[:, None]) * P + pid_p) * Q + offs_q[None, :]
    tl.store(Out + outbase, res)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        M, N, P, Q = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)

        BN, BK = 8, 32
        grid = (M, N // BN, P, Q // BK)
        _max_log2_kernel[grid](x, out, M, N, P, BN=BN, BK=BK, Q=Q)
        return out
