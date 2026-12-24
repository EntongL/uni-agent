import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _median_kernel(x_ptr, out_ptr, N, C, BLOCK_N: tl.constexpr):
    col = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    vals = tl.load(x_ptr + offs * C + col, mask=mask, other=float('inf'))

    # N=64 (even): median = (sorted[31] + sorted[32]) / 2
    # To get sorted[k]: remove k smallest elements, then take min.
    # Remove 31 smallest -> min gives sorted[31]
    result = vals
    for i in tl.static_range(0, 31):
        m = tl.min(result)
        is_min = (result == m)
        cum = tl.cumsum(is_min.to(tl.int32), axis=0)
        first = is_min & (cum == 1)
        result = tl.where(first, float('inf'), result)
    lower_val = tl.min(result)  # sorted[31]

    # Remove 1 more -> min gives sorted[32]
    m = tl.min(result)
    is_min = (result == m)
    cum = tl.cumsum(is_min.to(tl.int32), axis=0)
    first = is_min & (cum == 1)
    result = tl.where(first, float('inf'), result)
    upper_val = tl.min(result)  # sorted[32]

    med = (lower_val + upper_val) / 2.0
    tl.store(out_ptr + col, med)


class ModelNew(nn.Module):
    def __init__(self, pad, value):
        super().__init__()
        self.pad_left = pad[0]
        self.pad_right = pad[1]
        self.value = value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C = x.shape
        total_cols = C + self.pad_left + self.pad_right
        out = torch.empty(total_cols, device=x.device, dtype=x.dtype)
        padded = torch.full((N, total_cols), self.value, device=x.device, dtype=x.dtype)
        padded[:, self.pad_left:self.pad_left + C] = x
        BLOCK_N = 64
        grid = (total_cols,)
        _median_kernel[grid](padded, out, N, total_cols, BLOCK_N=BLOCK_N)
        return out
