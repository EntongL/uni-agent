import torch
import triton
import triton.language as tl


@triton.jit
def _triu_masked_select_kernel(x_ptr, out_ptr, R: tl.constexpr, C, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * R
    # start of each row r (within the row-major buffer) in masked-select index space
    start = base + tl.arange(0, R) * (R - tl.arange(0, R) - 1)
    n = R - tl.arange(0, R)  # count per row, n[r] = R - r
    # global flat offset of element (r, col) = (r*C + col) * R + col  (col = R-1-r)
    x_off = (tl.arange(0, R) * C + (R - 1 - tl.arange(0, R))) * R + (R - 1 - tl.arange(0, R))

    total = tl.sum(n, 0)
    acc = tl.zeros((BLOCK_SIZE,), dtype=x_ptr.dtype.element_ty)
    for s in range(0, BLOCK_SIZE):
        k = base + s
        m = k < total
        cnt = tl.sum(tl.where(m & (start <= k), 1, 0), 0)
        r = tl.sum(tl.where(m & (start <= k), tl.arange(0, R), 0), 0)
        sel = m & (cnt == r + 1)
        xval = tl.load(x_ptr + x_off, mask=sel, other=0.0)
        acc = tl.where(sel, xval, acc)
    out_off = base + tl.arange(0, BLOCK_SIZE)
    tl.store(out_ptr + out_off, acc, mask=out_off < total)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        R, C = x.shape
        n_per_row = R - torch.arange(R, device=x.device, dtype=torch.long)
        total = int(n_per_row.sum().item())
        if total == 0:
            return x.new_empty((0,))
        out = torch.empty((total,), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 256
        n_blocks = (total + BLOCK_SIZE - 1) // BLOCK_SIZE
        _triu_masked_select_kernel[(n_blocks,)](x, out, R, C, BLOCK_SIZE=BLOCK_SIZE)
        return out
