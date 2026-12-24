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
        self.min_value = float(min_value)

    def forward(self, x):
        x = x.contiguous()
        K = int(x.shape[-1])
        row_total = int(x.numel() // K)
        MIN_VAL = self.min_value
        out = torch.empty(row_total, device=x.device, dtype=x.dtype)
        # next_power_of_2 of a positive int is always >= 1; K >= 1 here.
        BLOCK_SIZE_K = int(triton.next_power_of_2(K))
        _clamp_min_max_kernel[(row_total,)](x, out, MIN_VAL, K, BLOCK_SIZE_K=BLOCK_SIZE_K)
        return out
