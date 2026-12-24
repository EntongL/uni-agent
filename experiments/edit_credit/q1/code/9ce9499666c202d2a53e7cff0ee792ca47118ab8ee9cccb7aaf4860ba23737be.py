import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _split_clamp_cat_kernel(
    x_ptr,
    out_ptr,
    x_stride,
    out_stride,
    n_elem,
    lo,
    hi,
    BLOCK_SIZE: tl.constexpr,
):
    # Each program handles a contiguous range of the linear (flattened)
    # tensor space.  The reference operator splits along one dim, clamps each
    # chunk, and concatenates back along the same dim.  Clamping is purely
    # elementwise and concatenation restores the original shape/order, so the
    # result equals an elementwise clamp of the input tensor.  We operate on
    # the flattened index space and map each flat index back to the original
    # (N, C, H, W) coordinate so the stored elementwise value lands at the
    # correct output location.
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem

    # map flat index -> (n, c, h, w)
    W = x_stride[3]
    H = x_stride[2]
    C = x_stride[1]
    n = offs // (C * H * W)
    rem = offs % (C * H * W)
    c = rem // (H * W)
    rem2 = rem % (H * W)
    h = rem2 // W
    w = rem2 % W

    x_off = n * x_stride[0] + c * x_stride[1] + h * x_stride[2] + w * x_stride[3]
    out_off = n * out_stride[0] + c * out_stride[1] + h * out_stride[2] + w * out_stride[3]

    xv = tl.load(x_ptr + x_off, mask=mask)
    yv = tl.clamp(xv, lo, hi)
    tl.store(out_ptr + out_off, yv, mask=mask)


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
        x_stride = x.stride()
        out_stride = out.stride()
        n_elem = x.numel()
        lo = self.min_value
        hi = self.max_value

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _split_clamp_cat_kernel[grid](
            x,
            out,
            x_stride[0], x_stride[1], x_stride[2], x_stride[3],
            out_stride[0], out_stride[1], out_stride[2], out_stride[3],
            n_elem,
            lo,
            hi,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
