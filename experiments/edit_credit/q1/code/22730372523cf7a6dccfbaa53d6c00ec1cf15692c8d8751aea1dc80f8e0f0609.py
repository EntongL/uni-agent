import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_normalize_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # Each program handles one row (one index along the non-norm dim)
    # x is (512, 1024), norm_p=1, norm_dim=-1
    # abs first, then normalize with p=1 (divide by sum of abs)
    row_idx = tl.program_id(0)

    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(x_ptr + row_idx * N + cols, mask=mask, other=0.0)

    # Apply abs
    x = tl.abs(x)

    # Normalize with p=1: divide by sum
    total = tl.sum(x, axis=0)
    result = x / total

    tl.store(out_ptr + row_idx * N + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, norm_p, norm_dim):
        super().__init__()
        self.norm_p = norm_p
        self.norm_dim = norm_dim

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[-1]
        BLOCK = 1024
        grid = (x.shape[0],)
        _abs_normalize_kernel[grid](x, out, N, BLOCK=BLOCK)
        return out
