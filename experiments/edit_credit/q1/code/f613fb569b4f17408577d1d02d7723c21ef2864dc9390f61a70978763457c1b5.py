import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _clamp_kernel(X, Y, N, MIN_VAL, MAX_VAL, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    v = tl.load(X + offs, mask=mask)
    v = tl.minimum(v, MAX_VAL)
    v = tl.maximum(v, MIN_VAL)
    tl.store(Y + offs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, split_size, num_splits, min_value, max_value):
        super().__init__()
        self.input_size = input_size
        self.split_size = split_size
        self.num_splits = num_splits
        self.min_value = min_value
        self.max_value = max_value

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        total = x.numel()
        MIN_VAL = float(self.min_value)
        MAX_VAL = float(self.max_value)

        # fast path: contiguous last dim, clamp each element to [min, max]
        if x.ndim >= 1 and self.input_size == x.ndim - 1 and x.stride(-1) == 1:
            last_dim = x.size(-1)
            SPLIT = int(self.split_size)
            num_splits_eff = last_dim // SPLIT
            inner = num_splits_eff * SPLIT
            if inner == last_dim:
                N = total
                BLOCK_SIZE = 1024
                grid = (triton.cdiv(N, BLOCK_SIZE),)
                _clamp_kernel[grid](x, out, N, MIN_VAL, MAX_VAL, BLOCK_SIZE=BLOCK_SIZE)
                return out

        # generic fallback: per-element clamp
        N = total
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _clamp_kernel[grid](x, out, N, MIN_VAL, MAX_VAL, BLOCK_SIZE=BLOCK_SIZE)
        return out
