import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_exp_kernel(x1_ptr, x2_ptr, out_ptr,
                    M, N,
                    K: tl.constexpr,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    x1_base = x1_ptr + pid_b * M * K
    x2_base = x2_ptr + pid_b * K * N
    out_base = out_ptr + pid_b * M * N

    om = pid_m * BM + tl.arange(0, BM)
    on = pid_n * BN + tl.arange(0, BN)
    ok = tl.arange(0, BK)

    mmask = om[:, None] < M
    nmask = on[None, :] < N
    kmask = ok[None, :] < K

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        kk = k0 + ok
        a = tl.load(x1_base + om[:, None] * K + kk[None, :],
                    mask=mmask & kmask, other=0.0)
        b = tl.load(x2_base + kk[:, None] * N + on[None, :],
                    mask=(kk[:, None] < K) & nmask, other=0.0)
        acc += tl.sum(a[:, :, None] * b[None, :, :], axis=1)

    res = tl.exp(acc)
    tl.store(out_base + om[:, None] * N + on[None, :], res,
             mask=(om[:, None] < M) & (on[None, :] < N))


class ModelNew(nn.Module):
    def __init__(self, batch_size):
        super().__init__()
        self.batch_size = batch_size

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        B, M, K = x1.shape
        _, K2, N = x2.shape
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        out = torch.empty((B, M, N), dtype=x1.dtype, device=x1.device)

        BM = triton.next_power_of_2(M)
        BN = triton.next_power_of_2(N)
        BK = triton.next_power_of_2(K)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_exp_kernel[grid](x1, x2, out, M, N,
                              K=K, BM=BM, BN=BN, BK=BK)
        return out
