import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_split_kernel(
    x_ptr,
    y0_ptr,
    y1_ptr,
    batch,
    col0,
    col1,
    total_cols,
    BLOCK: tl.constexpr,
):
    # Apply softplus to x and scatter columns [0, col0) into y0 and
    # columns [col0, col0+col1) into y1, matching nn.Softplus (beta=1,
    # threshold=20) followed by torch.split_with_sizes.
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    rows_per_prog = tl.cdiv(batch, nprogs)
    row_start = pid * rows_per_prog
    row_end = tl.minimum(row_start + rows_per_prog, batch)

    c0 = tl.arange(0, BLOCK)
    m0 = c0 < col0
    c1 = tl.arange(0, BLOCK)
    m1 = c1 < col1

    for row in range(row_start, row_end):
        # first chunk: columns [0, col0)
        off0 = row * total_cols + c0
        x0 = tl.load(x_ptr + off0, mask=m0, other=0.0)
        x0 = tl.where(x0 > 20.0, x0, tl.log(1.0 + tl.exp(x0)))
        tl.store(y0_ptr + row * col0 + c0, x0, mask=m0)
        # second chunk: columns [col0, col0+col1)
        off1 = row * total_cols + col0 + c1
        x1 = tl.load(x_ptr + off1, mask=m1, other=0.0)
        x1 = tl.where(x1 > 20.0, x1, tl.log(1.0 + tl.exp(x1)))
        tl.store(y1_ptr + row * col1 + c1, x1, mask=m1)


class ModelNew(nn.Module):
    def __init__(self, n_classes, split_sizes):
        super().__init__()
        self.softplus = nn.Softplus()
        self.split_sizes = list(split_sizes)
        self.n_classes = n_classes

    def forward(self, x):
        batch, input_size = x.shape
        col0 = self.split_sizes[0]
        col1 = self.split_sizes[1]
        total_cols = col0 + col1
        y0 = torch.empty((batch, col0), dtype=x.dtype, device=x.device)
        y1 = torch.empty((batch, col1), dtype=x.dtype, device=x.device)
        BLOCK = 128
        grid = (256,)
        _softplus_split_kernel[grid](
            x, y0, y1, batch, col0, col1, total_cols, BLOCK=BLOCK
        )
        return (y0, y1)
