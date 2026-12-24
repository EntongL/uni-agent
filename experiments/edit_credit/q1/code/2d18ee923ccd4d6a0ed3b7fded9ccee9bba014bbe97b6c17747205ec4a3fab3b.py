import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, Out,
                     M, N, P,
                     BM: tl.constexpr, BN: tl.constexpr,
                     K):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, K)

    base = offs_m[:, None, None] * (N * P) + offs_n[None, :, None]
    mval = tl.full([BM, BN], float("-inf"), dtype=tl.float32)

    for k0 in range(0, M):
        ptr = X + base + k0 * P
        tile = tl.load(ptr)
        mval = tl.maximum(mval, tile)

    res = tl.log2(mval)
    out_base = offs_m[:, None] * P + offs_n[None, :]
    tl.store(Out + out_base, res)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        M, N, P, Q = x.shape
        x = x.contiguous()
        out = torch.empty((M, 1, P, Q), dtype=x.dtype, device=x.device)

        BM = 16
        BN = 64
        grid = (M // BM, P // BN)
        _max_log2_kernel[grid](x, out, M, N, P, BM=BM, BN=BN, K=Q)
        return out
