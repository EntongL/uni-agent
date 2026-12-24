import torch
import triton
import triton.language as tl


@triton.jit
def _triu_polar_kernel(
    x_ptr, y_ptr, out_ptr,
    ROWS, COLS,
    BM: tl.constexpr, BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    row_mask = offs_m < ROWS
    col_mask = offs_n < COLS
    valid = row_mask[:, None] & col_mask[None, :]

    x = tl.load(x_ptr + offs_m[:, None] * COLS + offs_n[None, :], mask=valid, other=0.0)
    yp = tl.load(y_ptr + offs_m[:, None] * COLS + offs_n[None, :], mask=valid, other=0.0)

    # triu diagonal=1 : keep strictly upper triangle (col > row)
    triu_mask = (offs_n[None, :] > offs_m[:, None]) & valid
    xx = tl.where(triu_mask, x, 0.0)

    cosv = tl.cos(xx)
    sinv = tl.sin(xx)
    chv = tl.cosh(xx)
    shv = tl.sinh(xx)

    real = cosv * chv + sinv * shv
    imag = cosv * shv - sinv * chv

    tl.store(out_ptr + (offs_m[:, None] * COLS + offs_n[None, :]) * 2, real, mask=valid)
    tl.store(out_ptr + (offs_m[:, None] * COLS + offs_n[None, :]) * 2 + 1, imag, mask=valid)


class ModelNew(torch.nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        ROWS = x.shape[0]
        COLS = x.shape[1]
        out = torch.empty((ROWS, COLS, 2), dtype=x.dtype, device=x.device)
        BM = min(16, triton.next_power_of_2(ROWS))
        BN = min(16, triton.next_power_of_2(COLS))
        grid = (triton.cdiv(ROWS, BM), triton.cdiv(COLS, BN))
        _triu_polar_kernel[grid](x, y, out, ROWS, COLS, BM=BM, BN=BN)
        return out.view(ROWS, COLS).to(torch.complex64)
