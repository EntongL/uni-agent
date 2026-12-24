import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_exp_kernel(x1_ptr, x2_ptr, out_ptr,
                    M, N, K,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_b = tl.program_id(0)

    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)

    mask_m = rm < M
    mask_n = rn < N
    mask_k = rk < K

    x1_base = x1_ptr + pid_b * M * K
    x2_base = x2_ptr + pid_b * K * N
    out_base = out_ptr + pid_b * M * N

    acc = tl.zeros((BM, BN), dtype=x1_ptr.dtype.element_ty)
    for k0 in range(0, K, BK):
        rk_off = k0 + rk
        a = tl.load(x1_base + rm[:, None] * K + rk_off[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(x2_base + rk_off[:, None] * N + rn[None, :],
                    mask=mask_k[:, None] & mask_n[None, :], other=0.0)
        acc += tl.sum(a[:, :, None] * b[None, :, :], axis=1)

    acc = tl.exp(acc)
    tl.store(out_base + rm[:, None] * N + rn[None, :], acc,
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, batch_size):
        super().__init__()
        self.batch_size = batch_size

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        B, M, K = x1.shape
        _, _, N = x2.shape
        out = torch.empty((B, M, N), device=x1.device, dtype=x1.dtype)

        BM = triton.next_power_of_2(M)
        BN = triton.next_power_of_2(N)
        BK = triton.next_power_of_2(K)

        grid = (B,)
        _bmm_exp_kernel[grid](x1, x2, out, M, N, K, BM=BM, BN=BN, BK=BK)
        return out
