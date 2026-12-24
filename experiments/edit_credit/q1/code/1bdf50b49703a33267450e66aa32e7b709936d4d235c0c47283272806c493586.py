import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_exp_kernel(x1_ptr, x2_ptr, out_ptr,
                    M, N, K,
                    BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    x1_base = x1_ptr + pid_b * M * K
    x2_base = x2_ptr + pid_b * K * N
    out_base = out_ptr + pid_b * M * N

    om = pid_m * BM + tl.arange(0, BM)
    on = pid_n * BN + tl.arange(0, BN)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K):
        a = tl.load(x1_base + om * K + k)
        b = tl.load(x2_base + k * N + on)
        for j in range(0, BN):
            bj = tl.sum(tl.where(on == j, b, 0.0))
            col = a * bj
            acc += tl.where(on[None, :] == j, col[:, None], 0.0)

    res = tl.exp(acc)
    tl.store(out_base + om[:, None] * N + on[None, :], res)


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

        grid = (1, 1, B)
        _bmm_exp_kernel[grid](x1, x2, out, M, N, K, BM=BM, BN=BN)
        return out
