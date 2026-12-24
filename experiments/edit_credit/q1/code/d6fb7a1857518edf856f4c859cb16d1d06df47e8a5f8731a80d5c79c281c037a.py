import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _polar_kernel(r_ptr, theta_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    r = tl.load(r_ptr + offs, mask=mask)
    th = tl.load(theta_ptr + offs, mask=mask)
    real = r * tl.cos(th)
    imag = r * tl.sin(th)
    # torch.polar returns a 1-D complex tensor of the same shape as r/theta.
    # A contiguous complex64 tensor is interleaved [real, imag, real, imag, ...],
    # so write the two parts at the even / odd offsets of a float32 buffer.
    base = offs.to(tl.int64) * 2
    tl.store(out_ptr + base, real, mask=mask)
    tl.store(out_ptr + base + 1, imag, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x, y, r, theta):
        n = r.numel()
        buf = torch.empty(2 * n, dtype=torch.float32, device=r.device)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _polar_kernel[grid](r, theta, buf, n, BLOCK_SIZE=BLOCK_SIZE)
        # Reinterpret the interleaved float buffer as complex64 (same float memory
        # layout as torch.polar).  view(complex64) -> [n] complex -> reshape ->
        # [n,1] float -> view(complex64) -> [n] complex in r.shape.
        return buf.view(torch.complex64).reshape(n, 1).view(torch.float32).view(torch.complex64).reshape(r.shape)
