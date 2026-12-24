import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumprod_dim0_kernel(X, Y, M, N,
                         BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_n = tl.program_id(0)
    n0 = pid_n * BLOCK_N
    cols = n0 + tl.arange(0, BLOCK_N)
    col_mask = cols < N

    # running product of all fully-processed previous row blocks, per column
    running = tl.full((BLOCK_N,), 1.0, dtype=X.dtype.element_ty)

    for m_start in range(0, M, BLOCK_M):
        rows = m_start + tl.arange(0, BLOCK_M)
        row_mask = rows < M
        mask2d = row_mask[:, None] & col_mask[None, :]

        offs = rows[:, None] * N + cols[None, :]
        x = tl.load(X + offs, mask=mask2d, other=0.0)

        # neutralize out-of-range rows so they do not disturb in-block prefix product
        x = tl.where(row_mask[:, None], x, 1.0)

        cp = tl.cumprod(x, 0)  # inclusive prefix product within this row block, axis 0

        out = cp * running[None, :]
        tl.store(Y + offs, out, mask=mask2d)

        # block_total per column = cp value at the last valid row of this block.
        # invalid rows are a suffix, so the last valid lane holds the full block product.
        vc = tl.minimum(BLOCK_M, M - m_start)  # number of valid rows in this block
        last_valid = m_start + vc - 1
        sel = (rows == last_valid)[:, None] & col_mask[None, :]
        block_total = tl.sum(tl.where(sel, cp, 0.0), 0)
        running = running * block_total


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        if x.dim() == 1:
            M = x.shape[0]
            N = 1
            x2 = x.reshape(M, 1)
            out2 = out.reshape(M, 1)
        else:
            M = x.shape[0]
            N = x.shape[1]
            x2 = x
            out2 = out

        # fixed row tile; the kernel loop covers any M. column tile is a pow2 >= N.
        BLOCK_M = 16
        BLOCK_N = triton.next_power_of_2(N)
        grid = (triton.cdiv(N, BLOCK_N),)

        _cumprod_dim0_kernel[grid](x2, out2, M, N,
                                   BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out


def get_inputs():
    return [torch.randn(10, 5)]


def get_init_inputs():
    return []
