import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sum_kernel(x_ptr, y_ptr, out_ptr, B, M, K, N, BM, BN, BK):
    b = tl.program_id(0)
    m0 = tl.program_id(1)
    n0 = tl.program_id(2)

    offs_m = m0 * BM + tl.arange(0, BM)
    offs_n = n0 * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_base = x_ptr + b.to(tl.int64) * M * K
    y_base = y_ptr + b.to(tl.int64) * K * N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        koff = k + offs_k
        a = tl.load(x_base + offs_m[:, None] * K + koff[None, :])
        c = tl.load(y_base + koff[:, None] * N + offs_n[None, :])
        acc += tl.dot(a, c)
    tl.store(out_ptr + b * M * N + offs_m[:, None] * N + offs_n[None, :], acc)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x, y):
        x32 = x.contiguous().float()
        y32 = y.contiguous().float()
        B, M, K = x32.shape
        N = y32.shape[2]

        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(N), 64)
        BK = min(triton.next_power_of_2(K), 64)
        if BM < 16:
            BM = 16
        if BN < 16:
            BN = 16
        if BK < 16:
            BK = 16

        r = torch.empty((B, M, N), device=x32.device, dtype=torch.float32)
        grid = (B, triton.cdiv(M, BM), triton.cdiv(N, BN))
        _bmm_sum_kernel[grid](x32, y32, r, B, M, K, N, BM, BN, BK)

        out = torch.empty((), device=x32.device, dtype=torch.float32)
        out.copy_(r.sum().float())
        return out
