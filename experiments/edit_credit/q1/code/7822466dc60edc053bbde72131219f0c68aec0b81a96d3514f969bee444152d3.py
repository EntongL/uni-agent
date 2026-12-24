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

        # where a row is out of range, make its contribution neutral (1) so it
        # does not disturb the in-block prefix product; masked lanes are not stored.
        x = tl.where(row_mask[:, None], x, 1.0)

        cp = tl.cumprod(x, 0)  # inclusive prefix product within this row block, axis 0

        out = cp * running[None, :]

        tl.store(Y + offs, out, mask=mask2d)

        # total product of this valid row block per column -> fold into running
        # last valid lane product equals running-through-block; recompute via sum of logs is bad,
        # instead product over the block of x (neutralized out-of-range =1)
        block_total = tl.prod(x, 0)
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

        BLOCK_N = triton.next_power_of_2(max(1, N))
        # cap grid: number of column programs
        grid = (triton.cdiv(N, BLOCK_N),)

        # choose BLOCK_M to cover M in one tile when small, else a moderate tile
        BLOCK_M = min(triton.next_power_of_2(max(1, M)), 1024)
        # ensure at least a sane block and not exceeding; loop handles larger M
        _cumprod_dim0_kernel[grid](x2, out2, M, N,
                                   BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out


def get_inputs():
    return [torch.randn(10, 5)]


def get_init_inputs():
    return []
