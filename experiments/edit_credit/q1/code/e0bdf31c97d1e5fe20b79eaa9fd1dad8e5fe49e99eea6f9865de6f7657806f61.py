import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_tanh_kernel(x_ptr, out_ptr, dim_size, total_rows, ROWS_PER_PROG: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row_start = pid * ROWS_PER_PROG
    for r in range(ROW_PER_PROG):
        row = row_start + r
        if row < total_rows:
            base = x_ptr + row * dim_size
            best_val = tl.full([1], float('-inf'), dtype=tl.float32)
            best_idx = tl.full([1], 0, dtype=tl.int32)
            for start in range(0, dim_size, BLOCK):
                offs = start + tl.arange(0, BLOCK)
                mask = offs < dim_size
                vals = tl.load(base + offs, mask=mask, other=float('-inf'))
                is_new = (vals > best_val)
                best_val = tl.maximum(best_val, tl.max(vals))
                # find first index where vals == best_val in this block
                eq = (vals == best_val) & mask
                first_in_block = tl.min(tl.where(eq, offs, dim_size))
                # if first_in_block < current best_idx, update
                best_idx = tl.minimum(best_idx, first_in_block)
            result = tl.math.tanh(tl.float32(best_idx))
            tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        # x shape: (batch, 1, H, W) = (16, 1, 256, 256)
        # argmax over dim=1 (size 1), keepdim=True -> result shape (16, 1, 256, 256)
        # Since dim_size=1, argmax is always 0, tanh(0)=0
        # Reshape to 2D: rows = batch*H*W, dim_size = 1
        dim_size = shape[1]  # 1
        total_rows = shape[0] * shape[2] * shape[3]  # 16*256*256
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        out_2d = out.reshape(total_rows, dim_size)
        x_2d = x.reshape(total_rows, dim_size)

        BLOCK = 256
        ROWS_PER_PROG = 1
        grid = (triton.cdiv(total_rows, ROWS_PER_PROG),)
        _argmax_tanh_kernel[(grid,)](
            x_2d, out_2d, dim_size, total_rows,
            ROWS_PER_PROG=ROWS_PER_PROG, BLOCK=BLOCK,
        )
        return out
