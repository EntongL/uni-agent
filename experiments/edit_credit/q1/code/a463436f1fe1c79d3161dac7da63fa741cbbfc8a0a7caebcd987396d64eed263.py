import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_exp_kernel(x1_ptr, x2_ptr, out_ptr, M, N, K):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    x1_base = x1_ptr + pid_b * M * K
    x2_base = x2_ptr + pid_b * K * N

    acc = 0.0
    for k in range(0, K):
        a = tl.load(x1_base + pid_m * K + k)
        b = tl.load(x2_base + k * N + pid_n)
        acc = acc + a * b

    res = tl.exp(acc)
    out_ptr[pid_b * M * N + pid_m * N + pid_n] = res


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

        grid = (M, N, B)
        _bmm_exp_kernel[grid](x1, x2, out, M, N, K)
        return out
