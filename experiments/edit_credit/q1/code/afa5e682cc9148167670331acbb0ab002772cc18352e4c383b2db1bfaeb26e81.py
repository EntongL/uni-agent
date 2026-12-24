import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bitonic_sort_row(x_ptr, out_ptr, N, threshold, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=float("inf"))

    # Bitonic sort ascending over the full BLOCK_SIZE (power of two).
    # Masked tail lanes carry +inf so they sort to the end and are never stored.
    for k in tl.static_range(1, BLOCK_SIZE):
        for j in tl.static_range(k, 0, -2):
            jj = 1 << (j - 1)
            a = tl.where(offs < jj, x, tl.flip(x, 0))
            b = tl.where(offs < jj, tl.flip(x, 0), x)
            if (k & j) == 0:
                lo = tl.minimum(a, b)
                hi = tl.maximum(a, b)
            else:
                lo = tl.maximum(a, b)
                hi = tl.minimum(a, b)
            x = tl.where(offs < jj, lo, hi)

    y = tl.maximum(x - threshold, 0.0)
    tl.store(out_ptr + row * N + offs, y, mask=mask)


@triton.jit
def _sort_row_fallback(x_ptr, out_ptr, N, threshold, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=float("inf"))
    x = tl.sort(x, 0)
    y = tl.maximum(x - threshold, 0.0)
    tl.store(out_ptr + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, relu_threshold):
        super().__init__()
        self.input_size = input_size
        self.relu_threshold = relu_threshold

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        out = torch.empty_like(x)
        if N & (N - 1) == 0:
            _bitonic_sort_row[(B,)](x, out, N, self.relu_threshold, BLOCK_SIZE=N)
        else:
            BS = triton.next_power_of_2(N)
            _sort_row_fallback[(B,)](x, out, N, self.relu_threshold, BLOCK_SIZE=BS)
        return out
