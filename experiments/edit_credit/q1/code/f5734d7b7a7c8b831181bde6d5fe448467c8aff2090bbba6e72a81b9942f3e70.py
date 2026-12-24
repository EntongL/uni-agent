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

    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = pid_k * BK + tl.arange(0, BK)

    # input x has shape (M, N, P, Q); reduce over dim1 (size N) -> (M, P, Q)
    # element (m, n, k) lives at m*(N*P) + n*Q + k
    base = pid_m * (N * P) + offs_n[:, None] * Q + offs_k[None, :]
    mval = tl.full([BN, BK], float("-inf"), dtype=tl.float32)

    for j in range(M):
        tile = tl.load(X + base + j * P)
        mval = tl.maximum(mval, tile)

    res = tl.log2(mval)
    out_base = pid_m * Q + offs_n[:, None] * Q + offs_k[None, :]
    tl.store(Out + out_base, res)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        M, N, P, Q = x.shape
        x = x.contiguous()
        out = torch.empty((M, 1, P, Q), dtype=x.dtype, device=x.device)

        BN = 32
        BK = 32
        grid = (M, P // BN, Q // BK)
        _max_log2_kernel[grid](x, out, M, N, P, BN=BN, BK=BK, Q=Q)
        return out
