import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _median_kernel(x_ptr, out_ptr, N, C, BLOCK_C: tl.constexpr):
    # x is (N, C) already padded. Compute median along dim 0 for each column.
    col = tl.program_id(0)
    offs = tl.arange(0, BLOCK_C)
    mask = offs < N
    vals = tl.load(x_ptr + offs * C + col, mask=mask, other=float('inf'))
    # median of N values: sort and pick middle. Use a simple selection approach.
    # For even N, torch.median returns the lower middle (index N//2 - 1).
    # We compute the (N//2)-th smallest (0-indexed N//2 - 1 for even, N//2 for odd).
    # torch.median: for even count returns element at index count//2 - 1.
    # For odd count returns element at index count//2.
    # So index = (N - 1) // 2
    target = (N - 1) // 2
    # Count how many values are less than each candidate; pick the value whose
    # rank equals target. Use a two-pass: find the value v such that
    # count(vals < v) <= target and count(vals <= v) > target.
    # Simpler: iterative selection is hard in triton. Use sorting via repeated min.
    # N is small (64+7=71). Do selection by repeated argmin.
    result = vals
    for i in range(0, target + 1):
        m = tl.min(result)
        # remove one occurrence of m: set the first min to inf
        is_min = (result == m)
        # keep only first occurrence: use cumulative count
        cum = tl.cumsum(is_min.to(tl.int32), axis=0)
        first = is_min & (cum == 1)
        result = tl.where(first, float('inf'), result)
    med = tl.min(result)
    tl.store(out_ptr + col, med)


class ModelNew(nn.Module):
    def __init__(self, pad, value):
        super().__init__()
        self.pad_left = pad[0]
        self.pad_right = pad[1]
        self.value = value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C = x.shape
        total = N + self.pad_left + self.pad_right
        out = torch.empty(C, device=x.device, dtype=x.dtype)
        # Build padded tensor in a buffer
        padded = torch.empty(total, C, device=x.device, dtype=x.dtype)
        # fill with value
        padded.fill_(self.value)
        # copy x into padded[pad_left:pad_left+N]
        padded[self.pad_left:self.pad_left + N] = x
        BLOCK_C = 128
        grid = (C,)
        _median_kernel[grid](padded, out, total, C, BLOCK_C=BLOCK_C)
        return out
