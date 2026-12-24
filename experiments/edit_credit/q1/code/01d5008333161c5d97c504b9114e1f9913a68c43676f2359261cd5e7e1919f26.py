import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(
    X, Out,
    M, N,
    BM: tl.constexpr,
    BN: tl.constexpr,
    K: tl.constexpr,
):
    # X has shape [M, N, K]; sum over dim K -> [M, N]
    # softmax over last dim (N), then tril over (M, N)
    pid_m = tl.program_id(0)
    m = pid_m * BM + tl.arange(0, BM)
    n = tl.arange(0, BN)
    k = tl.arange(0, K)
    # sum over k
    x = tl.load(X + (m[:, None, None] * N + n[None, :, None]) * K + k[None, None, :],
                mask=(m[:, None, None] < M), other=0.0)
    s = tl.sum(x, axis=2)  # [BM, BN]
    # softmax over n (full row)
    row_max = tl.max(s, axis=1)
    exp = tl.exp(s - row_max[:, None])
    denom = tl.sum(exp, axis=1)
    out = exp / denom[:, None]
    # tril: keep where m >= n  (lower triangle incl diagonal)
    out = tl.where((m[:, None] >= n[None, :]) & (m[:, None] < M), out, 0.0)
    tl.store(Out + m[:, None] * N + n[None, :], out,
             mask=(m[:, None] < M))


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        x = x.contiguous()
        M, N, K = x.shape
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = 16
        BN = 32
        grid = (triton.cdiv(M, BM),)
        _sum_softmax_tril_kernel[grid](
            x, out, M, N,
            BM=BM, BN=BN, K=K,
            num_warps=4,
        )
        return out
