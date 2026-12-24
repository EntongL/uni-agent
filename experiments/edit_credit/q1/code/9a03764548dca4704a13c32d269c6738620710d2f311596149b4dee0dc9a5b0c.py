import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_exp_kernel(X1, X2, Out,
                    B, M, N, K,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    bid = tl.program_id(2)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    x1_base = X1 + bid * (M * K)
    x2_base = X2 + bid * (K * N)
    out_base = Out + bid * (M * N)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kk in range(0, K, BK):
        a_ptrs = x1_base + rm[:, None] * K + (kk + rk)[None, :]
        b_ptrs = x2_base + (kk + rk)[:, None] * N + rn[None, :]
        a = tl.load(a_ptrs)
        bm = tl.load(b_ptrs)
        acc += tl.dot(a, bm)

    res = tl.exp(acc)
    out_ptrs = out_base + rm[:, None] * N + rn[None, :]
    tl.store(out_ptrs, res)


def _launch(x1, x2, out):
    B, M, K = x1.shape
    _, _, N = x2.shape
    BM = min(triton.next_power_of_2(M), 64)
    BN = min(triton.next_power_of_2(N), 64)
    BK = min(triton.next_power_of_2(K), 64)
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
    _bmm_exp_kernel[grid](x1, x2, out, B, M, N, K, BM=BM, BN=BN, BK=BK)
    return out


class ModelNew(nn.Module):
    def __init__(self, batch_size):
        super().__init__()
        self.batch_size = batch_size

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        B, M, K = x1.shape
        N = x2.shape[2]
        out = torch.empty((B, M, N), device=x1.device, dtype=x1.dtype)
        _launch(x1, x2, out)
        return out
