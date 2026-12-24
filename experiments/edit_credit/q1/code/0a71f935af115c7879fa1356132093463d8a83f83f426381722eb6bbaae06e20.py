import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _einsum_square_kernel(
    x_ptr,
    out_ptr,
    K,
    BLOCK: tl.constexpr,
):
    # Reference: out[i, j] = square(sum over k of x[i, j, k])
    # Each program reduces one row of length K (the last dimension).
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < K
    vals = tl.load(x_ptr + row * K + offs, mask=mask, other=0.0)
    s = tl.sum(vals, axis=0)
    tl.store(out_ptr + row, s * s)


class ModelNew(nn.Module):
    def __init__(self, input_size=None, reduction_indices=None):
        super().__init__()
        self.reduction_indices = reduction_indices

    def forward(self, x):
        shape = x.shape
        K = shape[-1]
        out = torch.empty(shape[:-1], dtype=x.dtype, device=x.device)
        n_rows = out.numel()
        if n_rows == 0:
            return out
        BLOCK = triton.next_power_of_2(K)
        grid = (n_rows,)
        _einsum_square_kernel[grid](x, out, K, BLOCK=BLOCK)
        return out
