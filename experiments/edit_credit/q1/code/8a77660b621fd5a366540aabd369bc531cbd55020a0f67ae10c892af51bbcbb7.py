import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_stack_kernel(X, Out, ROWS, COLS, CLIP, dim0_stride, dim1_stride, dim2_stride, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # output shape: (3, ROWS, COLS) when stack_dimension == 0
    # We write each of the 3 stacked copies.
    # Total elements per copy = ROWS * COLS
    # Use a 1D grid over copies * rows
    copy = pid // ROWS
    row = pid % ROWS
    cols = tl.arange(0, BLOCK)
    mask = cols < COLS
    vals = tl.load(X + row * dim1_stride + cols * dim2_stride, mask=mask)
    vals = tl.minimum(tl.maximum(vals, -CLIP), CLIP)
    out_ptr = Out + copy * dim0_stride + row * dim1_stride + cols * dim2_stride
    tl.store(out_ptr, vals, mask=mask)


@triton.jit
def _clip_stack_kernel_dim1(X, Out, ROWS, COLS, CLIP, dim0_stride, dim1_stride, dim2_stride, BLOCK: tl.constexpr):
    # stack_dimension == 1: output shape (ROWS, 3, COLS)
    pid = tl.program_id(0)
    # grid over rows * 3
    row = pid // 3
    slot = pid % 3
    cols = tl.arange(0, BLOCK)
    mask = cols < COLS
    vals = tl.load(X + row * dim1_stride + cols * dim2_stride, mask=mask)
    vals = tl.minimum(tl.maximum(vals, -CLIP), CLIP)
    out_ptr = Out + row * dim0_stride + slot * dim1_stride + cols * dim2_stride
    tl.store(out_ptr, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, stack_dimension):
        super().__init__()
        self.clip_value = clip_value
        self.stack_dimension = stack_dimension

    def forward(self, x):
        rows, cols = x.shape
        out_shape = list(x.shape)
        out_shape.insert(self.stack_dimension, 3)
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        # compute strides for output
        s2 = 1
        s1 = out_shape[2]
        s0 = out_shape[1] * out_shape[2]
        # input strides
        in_s1 = cols
        in_s2 = 1
        BLOCK = triton.next_power_of_2(cols)
        if self.stack_dimension == 0:
            grid = (3 * rows,)
            _clip_stack_kernel[grid](x, out, rows, cols, self.clip_value, s0, s1, s2, BLOCK=BLOCK)
        else:
            grid = (rows * 3,)
            _clip_stack_kernel_dim1[grid](x, out, rows, cols, self.clip_value, s0, s1, s2, BLOCK=BLOCK)
        return out
