import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_max_kernel(X, OUT, MIN_VAL, K, BLOCK_SIZE_K: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * K
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    mask_k = offs_k < K
    vals = tl.load(base + offs_k, mask=mask_k, other=float("-inf"))
    vals = tl.maximum(vals, MIN_VAL)
    res = tl.max(vals, 0)
    tl.store(OUT + row, res)


class ModelNew(nn.Module):
    def __init__(self, input_size, min_value):
        super().__init__()
        self.input_size = input_size
        self.min_value = min_value

    def forward(self, x):
        x = x.contiguous()
        K = x.shape[-1]
        row_total = x.numel() // K
        MIN_VAL = self.min_value.to(x.dtype)
        out = torch.empty(row_total, device=x.device, dtype=x.dtype)
        BLOCK_SIZE_K = max(triton.next_power_of_2(K), 1)
        grid = (row_total,)
        _clamp_min_max_kernel[(grid,)](x, out, MIN_VAL, K, BLOCK_SIZE_K=BLOCK_SIZE_K)
        return out
