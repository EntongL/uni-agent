import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sum_kernel(x_ptr, y_ptr, out_ptr, B, M, K, N, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, BB: tl.constexpr):
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    ib = tl.arange(0, BB)

    s = tl.zeros((BB,), dtype=tl.float32)
    for b in range(0, B):
        b64 = b.to(tl.int64)
        x_base = x_ptr + b64 * M * K
        y_base = y_ptr + b64 * K * N
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, K, BK):
            koff = k + offs_k
            a = tl.load(x_base + offs_m[:, None] * K + koff[None, :])
            c = tl.load(y_base + koff[:, None] * N + offs_n[None, :])
            acc += tl.dot(a, c)
        s = tl.where(ib == b, tl.sum(acc), s)
    tl.store(out_ptr + ib, s)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x, y):
        x32 = x.contiguous().float()
        y32 = y.contiguous().float()
        B, M, K = x32.shape
        N = y32.shape[2]

        BM = max(16, min(triton.next_power_of_2(M), 64))
        BN = max(16, min(triton.next_power_of_2(N), 64))
        BK = max(16, min(triton.next_power_of_2(K), 64))
        BB = max(16, min(triton.next_power_of_2(B), 64))

        out = torch.empty((B,), device=x32.device, dtype=torch.float32)
        _bmm_sum_kernel[(1,)](x32, y32, out, B, M, K, N, BM=BM, BN=BN, BK=BK, BB=BB)
        return out[0, 0]
