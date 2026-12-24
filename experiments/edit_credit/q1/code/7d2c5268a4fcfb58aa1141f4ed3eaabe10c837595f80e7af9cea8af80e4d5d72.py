import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_stack_kernel(
    x_ptr, out_ptr,
    M, K,
    clip_value,
    src_row_stride,   # = K (contiguous 2D input)
    out_base_stride,  # rows per output group
    out_row_stride,   # = K (contiguous output rows)
    BLOCK_SIZE: tl.constexpr,
):
    # Each program handles one output row.  For clip+stack of a 2D input the
    # rows are contiguous in both input and output for every stack dimension,
    # so each output row maps to a contiguous source row (no integer division
    # over large strides is required).
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK_SIZE)
    mask = col < K

    src_row = row // out_base_stride
    src_base = src_row * src_row_stride
    out_base = row * out_row_stride

    val = tl.load(x_ptr + src_base + col, mask=mask)
    val = tl.minimum(tl.maximum(val, -clip_value), clip_value)
    tl.store(out_ptr + out_base + col, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, stack_dimension):
        super().__init__()
        self.clip_value = clip_value
        self.stack_dimension = stack_dimension

    def forward(self, x):
        M0, M1 = x.shape
        if self.stack_dimension == 0:
            out = torch.empty((3, M0, M1), dtype=x.dtype, device=x.device)
            M, K, base = 3 * M0, M1, M1
        elif self.stack_dimension == 1:
            out = torch.empty((M0, 3, M1), dtype=x.dtype, device=x.device)
            M, K, base = 3 * M1, M0, M0
        else:
            out = torch.empty((M0, M1, 3), dtype=x.dtype, device=x.device)
            M, K, base = 3 * M0, M1, M1

        BLOCK_SIZE = max(1, triton.next_power_of_2(K))
        grid = (M,)

        _clip_stack_kernel[grid](
            x, out,
            M, K,
            self.clip_value,
            K,    # src_row_stride
            base, # out_base_stride
            K,    # out_row_stride
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
