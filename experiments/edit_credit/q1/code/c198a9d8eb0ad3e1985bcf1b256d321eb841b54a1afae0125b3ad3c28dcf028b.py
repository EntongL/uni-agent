import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_div_kernel(X1, X2, Out, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    batch = pid // num_n
    tile_n = pid % num_n

    m_start = 0
    n_start = tile_n * BN

    # pointers into batch
    x1_ptr = X1 + batch * M * K
    x2_ptr = X2 + batch * K * N
    out_ptr = Out + batch * M * N

    acc = tl.zeros((BM, BN), dtype=Out.dtype)
    for k in range(0, K, BK):
        a = tl.load(x1_ptr + (m_start + tl.arange(0, BM))[:, None] * K + (k + tl.arange(0, BK))[None, :])
        b = tl.load(x2_ptr + (k + tl.arange(0, BK))[:, None] * N + (n_start + tl.arange(0, BN))[None, :])
        acc += tl.dot(a, b)

    acc = acc / 2.0
    tl.store(out_ptr + (m_start + tl.arange(0, BM))[:, None] * N + (n_start + tl.arange(0, BN))[None, :], acc)


class ModelNew(torch.nn.Module):
    def forward(self, x1, x2):
        B, M, K = x1.shape
        N = x2.shape[2]
        out = torch.empty((B, M, N), dtype=x1.dtype, device=x1.device)
        grid = (B,)
        # use block sizes that cover the full M and N
        BM = triton.next_power_of_2(M)
        BN = triton.next_power_of_2(N)
        BK = triton.next_power_of_2(K)
        _bmm_div_kernel[grid](x1, x2, out, M, N, K, BM=BM, BN=BN, BK=BK)
        return out
