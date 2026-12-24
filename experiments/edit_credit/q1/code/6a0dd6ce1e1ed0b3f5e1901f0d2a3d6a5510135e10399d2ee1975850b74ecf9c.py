import torch
import triton
import triton.language as tl


@triton.jit
def _triu_polar_kernel(x_ptr, y_ptr, out_ptr, N,
                       BLOCK: tl.constexpr):
    # x: (N,N) real; y: (N,N) real; out: (N,N) complex
    # torch.polar(abs, phase) = abs * (cos(phase) + i sin(phase))
    row = tl.arange(0, BLOCK)
    col = tl.arange(0, BLOCK)
    x_off = row[:, None] * N + col[None, :]
    y_off = row[:, None] * N + col[None, :]
    m_off = row[:, None] * N + col[None, :]

    rmask = row < N
    cmask = col < N
    mask2 = rmask[:, None] & cmask[None, :]

    x = tl.load(x_ptr + x_off, mask=mask2, other=0.0)
    yy = tl.load(y_ptr + y_off, mask=mask2, other=0.0)

    # strict upper triangle (diagonal=1): keep only col > row
    ut = (col[None, :] > row[:, None]) & mask2
    x = tl.where(ut, x, 0.0)

    cosv = tl.cos(yy)
    sinv = tl.sin(yy)

    real = x * cosv
    imag = x * sinv

    tl.store(out_ptr + m_off, tl.complex(real, imag), mask=mask2)


class ModelNew(torch.nn.Module):
    def __init__(self, size):
        super(ModelNew, self).__init__()
        self.size = size

    def forward(self, x, y):
        N = x.shape[-1]
        if x.dtype == torch.float64:
            ct = torch.complex128
        else:
            ct = torch.complex64
        out = torch.empty(x.shape, dtype=ct, device=x.device)
        BLOCK = max(16, triton.next_power_of_2(N))
        _triu_polar_kernel[(1,)](x, y, out, N, BLOCK=BLOCK)
        return out
