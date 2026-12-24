import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_exp_kernel(x1_ptr, x2_ptr, out_ptr,
                    B, M, K, N,
                    BM: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)

    x1_base = x1_ptr + pid_b * M * K
    x2_base = x2_ptr + pid_b * K * N

    acc = tl.zeros((BM, BN), dtype=x1_ptr.dtype.element_ty)
    for k in range(0, K, BK):
        rk = k + tl.arange(0, BK)
        a = tl.load(x1_base + rm[:, None] * K + rk[None, :])
        b = tl.load(x2_base + rk[:, None] * N + rn[None, :])
        acc = tl.dot(a, b, acc)

    acc = tl.exp(acc)

    out_base = out_ptr + pid_b * M * N
    tl.store(out_base + rm[:, None] * N + rn[None, :], acc)


class ModelNew(nn.Module):
    def __init__(self, batch_size):
        super().__init__()
        self.batch_size = batch_size

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        B, M, K = x1.shape
        _, _, N = x2.shape
        out = torch.empty((B, M, N), device=x1.device, dtype=x1.dtype)

        BM = min(triton.next_power_of_2(M), 32)
        BN = min(triton.next_power_of_2(N), 32)
        BK = min(triton.next_power_of_2(K), 32)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_exp_kernel[grid](x1, x2, out, B, M, K, N, BM=BM, BK=BK, BN=BN)
        return out
