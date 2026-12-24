import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _median_kernel(x_ptr, out_ptr, N, C, BLOCK_N: tl.constexpr):
    # x is (N, C) already padded. Compute median along dim 0 for each column.
    # torch.median: for even N returns average of two middle elements,
    # for odd N returns the middle element.
    col = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    vals = tl.load(x_ptr + offs * C + col, mask=mask, other=float('inf'))

    # For even N: median = (element_at[N//2 - 1] + element_at[N//2]) / 2
    # For odd N:  median = element_at[N//2]
    # We need to find the k-th smallest element.
    # k_lower = (N - 1) // 2  (this is N//2 - 1 for even, N//2 for odd)
    # k_upper = N // 2        (this is N//2 for even, N//2 for odd)

    # Find k-th smallest by repeated min-removal
    # First find element at rank k_lower (0-indexed)
    k_lower = (N - 1) // 2
    k_upper = N // 2

    result = vals
    for i in range(0, k_lower + 1):
        m = tl.min(result)
        is_min = (result == m)
        cum = tl.cumsum(is_min.to(tl.int32), axis=0)
        first = is_min & (cum == 1)
        result = tl.where(first, float('inf'), result)
    lower_val = tl.min(result)

    if N % 2 == 0:
        # need one more element
        for i in range(0, 1):
            m = tl.min(result)
            is_min = (result == m)
            cum = tl.cumsum(is_min.to(tl.int32), axis=0)
            first = is_min & (cum == 1)
            result = tl.where(first, float('inf'), result)
        upper_val = tl.min(result)
        med = (lower_val + upper_val) / 2.0
    else:
        med = lower_val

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
        BLOCK_N = 128
        grid = (total_cols,)
        _median_kernel[grid](padded, out, N, total_cols, BLOCK_N=BLOCK_N)
        return out
