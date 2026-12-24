import torch
import triton
import triton.language as tl


@triton.jit
def _triu_polar_real(x_ptr, y_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # real = triu(x,1) * cos(y)   (torch.polar real channel)
    row = tl.arange(0, BLOCK)
    col = tl.arange(0, BLOCK)
    off = row[:, None] * N + col[None, :]
    mask2 = (row < N)[:, None] & (col < N)[None, :]
    x = tl.load(x_ptr + off, mask=mask2, other=0.0)
    yy = tl.load(y_ptr + off, mask=mask2, other=0.0)
    x = tl.where((col[None, :] > row[:, None]) & mask2, x, 0.0)
    tl.store(out_ptr + off, x * tl.cos(yy), mask=mask2)


@triton.jit
def _triu_polar_imag(x_ptr, y_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # imag = triu(x,1) * sin(y)   (torch.polar imag channel)
    row = tl.arange(0, BLOCK)
    col = tl.arange(0, BLOCK)
    off = row[:, None] * N + col[None, :]
    mask2 = (row < N)[:, None] & (col < N)[None, :]
    x = tl.load(x_ptr + off, mask=mask2, other=0.0)
    yy = tl.load(y_ptr + off, mask=mask2, other=0.0)
    x = tl.where((col[None, :] > row[:, None]) & mask2, x, 0.0)
    tl.store(out_ptr + off, x * tl.sin(yy), mask=mask2)


class ModelNew(torch.nn.Module):
    def __init__(self, size):
        super(ModelNew, self).__init__()
        self.size = size

    def forward(self, x, y):
        N = x.shape[-1]
        rt = torch.float64 if x.dtype == torch.float64 else torch.float32
        ct = torch.complex128 if rt == torch.float64 else torch.complex64

        real = torch.empty(N, N, dtype=rt, device=x.device)
        imag = torch.empty(N, N, dtype=rt, device=x.device)
        BLOCK = max(16, triton.next_power_of_2(N))
        _triu_polar_real[(1,)](x, y, real, N, BLOCK=BLOCK)
        _triu_polar_imag[(1,)](x, y, imag, N, BLOCK=BLOCK)

        # out[i,j] = real[i,j] + i*imag[i,j], both channels Triton-computed.
        out = torch.empty(N, N, dtype=ct, device=x.device)
        out.real.copy_(real)
        out.imag.copy_(imag)
        return out
