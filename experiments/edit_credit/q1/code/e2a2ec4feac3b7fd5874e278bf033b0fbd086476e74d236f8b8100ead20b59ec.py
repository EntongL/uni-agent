import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_exp_kernel(X1, X2, Out,
                    M, N, K: tl.constexpr,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    bid = tl.program_id(2)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    # x1[b, m, k] flat = b*M*K + m*K + k  -> a_ptrs (BM, BK): row=m, col=k
    a_ptrs = X1 + bid * (M * K) + rm[:, None] * K + rk[None, :]
    # x2[b, k, n] flat = b*K*N + k*N + n  -> b_ptrs (BK, BN): row=k, col=n
    b_ptrs = X2 + bid * (K * N) + rk[:, None] * N + rn[None, :]

    m_mask = rm[:, None] < M
    n_mask = rn[None, :] < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in tl.static_range(0, K, BK):
        k_mask = rk < K
        a_mask = m_mask & k_mask[None, :]
        b_mask = k_mask[:, None] & n_mask
        a = tl.load(a_ptrs, mask=a_mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptrs, mask=b_mask, other=0.0).to(tl.float32)
        acc += tl.sum(a[:, :, None] * b[None, :, :], 1)
        a_ptrs += BK
        b_ptrs += BK

    res = tl.exp(acc)

    out_ptrs = Out + bid * (M * N) + rm[:, None] * N + rn[None, :]
    tl.store(out_ptrs, res, mask=m_mask & n_mask)


def _launch(x1, x2, out):
    B, M, K = x1.shape
    _, _, N = x2.shape
    BM = triton.next_power_of_2(M)
    BN = triton.next_power_of_2(N)
    BK = triton.next_power_of_2(K)
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
    _bmm_exp_kernel[grid](x1, x2, out, M, N, K, BM=BM, BN=BN, BK=BK)
    return out


class ModelNew(nn.Module):
    def __init__(self, batch_size):
        super().__init__()
        self.batch_size = batch_size

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        B, M, K = x1.shape
        N = x2.shape[2]
        xf = x1.to(torch.float32)
        yf = x2.to(torch.float32)
        out = torch.empty((B, M, N), device=x1.device, dtype=torch.float32)
        _launch(xf, yf, out)
        return out
