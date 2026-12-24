import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(X, Out, ROWS, LAST, M: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row = pid * M + tl.arange(0, M)
    row_mask = row < ROWS
    m = tl.full([M], float('inf'), dtype=tl.float32)
    for start in range(0, LAST, BLOCK):
        col = start + tl.arange(0, BLOCK)
        col_mask = col < LAST
        mask = row_mask[:, None] & col_mask[None, :]
        vals = tl.load(X + row[:, None] * LAST + col[None, :], mask=mask, other=float('inf'))
        m = tl.minimum(m, tl.min(vals, axis=1))
    tl.store(Out + row, m * m, mask=row_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        total = x.numel()
        last = shape[-1]
        n_rows = total // last
        out = torch.empty(n_rows, dtype=x.dtype, device=x.device)
        M = 32
        BLOCK = 32
        grid = ((n_rows + M - 1) // M,)
        _min_mul_kernel[grid](x, out, n_rows, last, M=M, BLOCK=BLOCK)
        return out.reshape(shape[:-1])
