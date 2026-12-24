import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_sqrt_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    best_val = tl.full([BLOCK_N], -1, dtype=tl.int64)
    best_idx = tl.full([BLOCK_N], 0, dtype=tl.int64)
    for start in range(0, N, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        mask = offs < N
        vals = tl.load(base + offs, mask=mask, other=-1)
        is_max = (vals > best_val) & mask
        best_val = tl.where(is_max, vals, best_val)
        best_idx = tl.where(is_max, offs, best_idx)
    # argmax = smallest index holding the max value
    max_val = tl.max(best_val)
    eq = (best_val == max_val) & (best_idx < N)
    result_idx = tl.min(tl.where(eq, best_idx, N))
    result = tl.sqrt(result_idx.to(tl.float32))
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((x.shape[0],), dtype=torch.float32, device=x.device)
        N = x.shape[1]
        BLOCK_N = 128
        grid = (x.shape[0],)
        _argmax_sqrt_kernel[grid](x, out, N, BLOCK_N=BLOCK_N)
        return out
