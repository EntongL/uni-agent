import torch
import triton
import triton.language as tl


@triton.jit
def _triu_polar_kernel(
    X, Y, OUT,
    M, N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    row_mask = rm < M
    col_mask = rn < N

    x_ptr = X + rm[:, None] * N + rn[None, :]
    y_ptr = Y + rm[:, None] * N + rn[None, :]

    x = tl.load(x_ptr, mask=row_mask[:, None] & col_mask[None, :], other=0.0)
    yv = tl.load(y_ptr, mask=row_mask[:, None] & col_mask[None, :], other=0.0)

    # triu(x, diagonal=1): keep strictly upper triangle (col > row), else 0
    keep = rn[None, :] > rm[:, None]
    xt = tl.where(keep, x, 0.0)

    cosv = tl.cos(yv)
    sinv = tl.sin(yv)
    re = xt * cosv
    im = xt * sinv

    # complex tensor memory layout: interleaved real/imag per element with 2-stride
    out_c = OUT + (rm[:, None] * N + rn[None, :]) * 2
    tl.store(out_c, re, mask=row_mask[:, None] & col_mask[None, :])
    tl.store(out_c + 1, im, mask=row_mask[:, None] & col_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        M, N = x.shape
        out = torch.empty((M, N), dtype=torch.cfloat, device=x.device)

        BLOCK_M = triton.next_power_of_2(M)
        BLOCK_N = triton.next_power_of_2(N)
        grid = (1, 1)
        _triu_polar_kernel[grid](x, y, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
