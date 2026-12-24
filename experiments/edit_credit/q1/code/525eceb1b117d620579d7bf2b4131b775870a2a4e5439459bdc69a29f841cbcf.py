import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_ge_kernel(X_PTR, ADD_PTR, OUT_PTR,
                   comparison_value,
                   MN, K,
                   BLOCK_MN: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_mn = tl.program_id(0)
    pid_k = tl.program_id(1)

    mn_offsets = pid_mn * BLOCK_MN + tl.arange(0, BLOCK_MN)
    k_offsets = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)

    mn_mask = mn_offsets < MN
    k_mask = k_offsets < K
    mask2d = mn_mask[:, None] & k_mask[None, :]

    x = tl.load(X_PTR + mn_offsets[:, None] * K + k_offsets[None, :], mask=mask2d, other=0.0)
    add = tl.load(ADD_PTR + k_offsets, mask=k_mask, other=0.0)
    result = (x + add[None, :]) >= comparison_value
    tl.store(OUT_PTR + mn_offsets[:, None] * K + k_offsets[None, :], result, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, input_size, addition_value, comparison_value):
        super().__init__()
        self.input_size = input_size
        self.addition_value = nn.Parameter(torch.randn(addition_value))
        self.comparison_value = comparison_value

    def forward(self, x):
        MN, K = x.shape
        out = torch.empty((MN, K), dtype=torch.bool, device=x.device)
        BLOCK_MN = 16
        BLOCK_K = 64
        grid = (triton.cdiv(MN, BLOCK_MN), triton.cdiv(K, BLOCK_K))
        _add_ge_kernel[grid](
            x, self.addition_value, out,
            self.comparison_value,
            MN, K,
            BLOCK_MN=BLOCK_MN, BLOCK_K=BLOCK_K,
        )
        return out
