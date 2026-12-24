import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_exp_kernel(
    x_ptr, out_ptr,
    num_elements_per_row,
    num_rows,
    BLOCK_SIZE: tl.constexpr,
):
    # Each program handles one row (one dim=1 slice)
    row_idx = tl.program_id(0)
    # offset within the batch: each row is num_elements_per_row elements
    # total layout: (batch, height, width), softmax along height (dim=1)
    # row_idx maps to (batch_idx, width_idx)
    # batch_idx = row_idx // width, width_idx = row_idx % width
    # We need to figure out width from num_rows: num_rows = batch * width
    # Actually, let's think differently.
    # The tensor is (batch, height, width). Softmax along dim=1 (height).
    # Each output element (b, h, w) = exp(softmax(x[b, :, w])[h])
    # So for each (b, w) pair, we compute softmax over h.
    # Number of such pairs = batch * width
    # Each pair has height elements.

    # Load the row of length height (num_elements_per_row = height)
    # The row for (b, w) starts at b * height * width + w, and strides by width
    # This is a strided access. Let's use a different approach.

    # Actually, let's flatten: for each (b, w), the elements are at:
    # x_ptr[b * height * width + h * width + w] for h in range(height)
    # So the stride is width.

    # Let's pass width as a parameter
    # row_idx = b * width + w
    # base = row_idx // width * height * width + row_idx % width
    # elements at base + h * width for h in range(height)

    # Simpler: pass height, width as params
    # Let me restructure.


@triton.jit
def _softmax_exp_kernel_v2(
    x_ptr, out_ptr,
    height, width,
    BLOCK_HEIGHT: tl.constexpr,
):
    # Program grid: (batch * width,)
    # Each program handles one (b, w) pair, computing softmax over height dim
    bw_idx = tl.program_id(0)
    b_idx = bw_idx // width
    w_idx = bw_idx % width

    # Load the column: x[b, :, w]
    # Addresses: x_ptr + (b_idx * height + h) * width + w_idx for h in range(height)
    h_offsets = tl.arange(0, BLOCK_HEIGHT)
    mask = h_offsets < height
    addr = (b_idx * height + h_offsets) * width + w_idx
    x_vals = tl.load(x_ptr + addr, mask=mask, other=float('-inf'))

    # Softmax
    x_max = tl.max(x_vals, axis=0)
    x_exp = tl.exp(x_vals - x_max)
    x_sum = tl.sum(x_exp, axis=0)
    softmax_result = x_exp / x_sum

    # Exp of softmax
    result = tl.exp(softmax_result)

    # Store
    tl.store(out_ptr + addr, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        height, width = x.shape[1], x.shape[2]
        batch = x.shape[0]
        grid = (batch * width,)
        BLOCK_HEIGHT = triton.next_power_of_2(height)
        _softmax_exp_kernel_v2[grid](x, out, height, width, BLOCK_HEIGHT=BLOCK_HEIGHT)
        return out
