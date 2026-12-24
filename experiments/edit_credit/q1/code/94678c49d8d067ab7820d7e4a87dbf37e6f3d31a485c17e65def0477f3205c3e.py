import torch
import triton
import triton.language as tl


@triton.jit
def _triu_polar_kernel(
    X, Y, OUT,          # OUT is a float32 buffer; per (row,col): re at 2*col, im at 2*col+1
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
    mask2 = row_mask[:, None] & col_mask[None, :]

    x_ptr = X + rm[:, None] * N + rn[None, :]
    y_ptr = Y + rm[:, None] * N + rn[None, :]

    x = tl.load(x_ptr, mask=mask2, other=0.0)
    yv = tl.load(y_ptr, mask=mask2, other=0.0)

    # triu(x, diagonal=1): keep strictly upper triangle (col > row), else 0
    keep = rn[None, :] > rm[:, None]
    xt = tl.where(keep, x, 0.0)

    cosv = tl.cos(yv)
    sinv = tl.sin(yv)
    re = xt * cosv
    im = xt * sinv

    # OUT float32 layout: [row][2*col]; re at 2*col, im at 2*col+1  (cfloat-contiguous order)
    base = rm[:, None] * (2 * N) + rn[None, :] * 2
    tl.store(OUT + base, re, mask=mask2)
    tl.store(OUT + base + 1, im, mask=mask2)


class ModelNew(torch.nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        M, N = x.shape
        dev = x.device

        # plain float32 scratch; interleaved (re,im) per element == cfloat-contiguous order
        scratch = torch.empty((M, 2 * N), dtype=torch.float32, device=dev)
        grid = (1, 1)
        BLOCK_M = triton.next_power_of_2(M)
        BLOCK_N = triton.next_power_of_2(N)
        _triu_polar_kernel[grid](x, y, scratch, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)

        # legal complex reinterpretation: contiguous 32-bit base, even last dim -> 64-bit complex
        out = scratch.view(torch.cfloat)
        return out
