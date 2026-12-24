import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_stack_kernel(
    x_ptr, out_ptr,
    M, K,
    clip_value,
    src_row_stride,
    out_base_stride,
    out_row_stride,
    BLOCK_SIZE: tl.constexpr,
):
    # Each program handles one (output_row, col_block).
    # For a 3D clip+stack, each output row maps to a contiguous source row
    # regardless of which axis is the stack dimension.
    pid = tl.program_id(0)
    row = pid // (K // BLOCK_SIZE)
    cb = pid % (K // BLOCK_SIZE)

    col = cb * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = col < K

    val = tl.load(x_ptr + row * src_row_stride + col, mask=mask)
    val = tl.minimum(tl.maximum(val, -clip_value), clip_value)

    tl.store(out_ptr + row * out_base_stride + cb * out_row_stride + col, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, stack_dimension):
        super().__init__()
        self.clip_value = clip_value
        self.stack_dimension = stack_dimension

    def forward(self, x):
        if self.stack_dimension == 0:
            out = torch.empty((3, x.shape[0], x.shape[1]), dtype=x.dtype, device=x.device)
            M, K = 3 * x.shape[0], x.shape[1]
        elif self.stack_dimension == 1:
            out = torch.empty((x.shape[0], 3, x.shape[1]), dtype=x.dtype, device=x.device)
            M, K = 3 * x.shape[1], x.shape[0]
        else:
            out = torch.empty((x.shape[0], x.shape[1], 3), dtype=x.dtype, device=x.device)
            M, K = 3 * x.shape[0], x.shape[1]

        BLOCK_SIZE = 64
        num_col_blocks = K // BLOCK_SIZE
        grid = (M * num_col_blocks,)

        _clip_stack_kernel[grid](
            x, out,
            M, K,
            self.clip_value,
            K,          # source row stride
            x.shape[1], # out base stride (rows per group)
            K,          # out row stride
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
