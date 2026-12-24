import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_ge_kernel(X_ptr, ADD_ptr, OUT_ptr,
                   comp_val,
                   M, K,
                   BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)

    mask_m = offs_m < M
    mask_k = offs_k < K
    mask2d = mask_m[:, None] & mask_k[None, :]

    x = tl.load(X_ptr + offs_m[:, None] * K + offs_k[None, :], mask=mask2d)
    add_val = tl.load(ADD_ptr + offs_k, mask=mask_k, other=0.0)
    result = (x + add_val[None, :]) >= comp_val
    tl.store(OUT_ptr + offs_m[:, None] * K + offs_k[None, :], result, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, input_size, addition_value, comparison_value):
        super().__init__()
        self.input_size = input_size
        self.addition_value = nn.Parameter(torch.randn(addition_value))
        self.comparison_value = comparison_value

    def forward(self, x):
        M, K = x.shape
        out_bool = torch.empty((M, K), dtype=torch.bool, device=x.device)
        BLOCK_M = triton.next_power_of_2(M)
        BLOCK_K = triton.next_power_of_2(K)
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(K, BLOCK_K))
        _add_ge_kernel[grid](
            x, self.addition_value, out_bool,
            self.comparison_value,
            M, K,
            BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K,
        )
        return out_bool
