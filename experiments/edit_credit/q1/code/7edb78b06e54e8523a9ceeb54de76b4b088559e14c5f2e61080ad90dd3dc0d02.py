import torch
import triton
import triton.language as tl


@triton.jit
def _triu_polar_kernel(x_ptr, y_ptr, out_ptr,
                       M, N, total,
                       BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total

    row = offs // N
    col = offs % N

    triu_mask = (col > row)

    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + offs, mask=mask, other=0.0)

    x = tl.where(triu_mask, x, 0.0)

    cy = tl.cos(y)
    sy = tl.sin(y)

    real = x * cy
    imag = x * sy

    tl.store(out_ptr + offs * 2, real, mask=mask)
    tl.store(out_ptr + offs * 2 + 1, imag, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        M, N = x.shape
        total = M * N
        out = torch.empty((M, N), dtype=torch.complex64, device=x.device)
        out_flat = out.view(torch.float32)

        BLOCK = 16
        grid = (triton.cdiv(total, BLOCK),)
        _triu_polar_kernel[grid](x, y, out_flat, M, N, total, BLOCK=BLOCK)
        return out
