import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_stack_kernel(x_ptr, out_ptr, M, N, clip_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    rows_per_block = tl.cdiv(M, BLOCK)
    row = pid // rows_per_block
    col_block = pid % rows_per_block
    col_off = col_block * BLOCK + tl.arange(0, BLOCK)
    row_off = row
    mask = (col_off < N) & (row_off < M)
    x = tl.load(x_ptr + row_off * N + col_off, mask=mask, other=0.0)
    x = tl.minimum(tl.maximum(x, -clip_value), clip_value)
    # out shape: (M, 3, N) when stack_dimension=1 ; (3, M, N) when 0
    # reference default stack_dimension=0 -> shape (3, M, N)
    out = tl.broadcast_to(x, (1, BLOCK))
    # store into 3 slices
    for k in tl.range(0, 3):
        tl.store(out_ptr + k * M * N + row_off * N + col_off, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, stack_dimension):
        super().__init__()
        self.clip_value = clip_value
        self.stack_dimension = stack_dimension

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((3, M, N), dtype=x.dtype, device=x.device)
        BLOCK = 128
        rows_per_block = tl.cdiv(M, BLOCK) if False else (M + BLOCK - 1) // BLOCK
        grid = (M * rows_per_block,)
        _clip_stack_kernel[(grid,)](x, out, M, N, self.clip_value, BLOCK=BLOCK)
        if self.stack_dimension == 0:
            return out
        else:
            return torch.transpose(out, 0, 1)
