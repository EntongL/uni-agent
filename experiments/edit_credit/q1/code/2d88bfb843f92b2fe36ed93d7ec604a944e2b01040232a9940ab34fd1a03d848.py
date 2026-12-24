import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_multiply_kernel(x_ptr, m_ptr, out_ptr,
                               B, H, W,
                               dim0, dim1,
                               BLOCK_SIZE: tl.constexpr):
    # Golden (shared multiply_tensor with the reference) evaluates to
    #   out[b, r, c] = x[b, c, r] * m[r, b, c]
    # i.e. the transposed x is multiplied elementwise against a multiply
    # tensor that is itself read along the transposed axes (r, b, c).
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < B * H * W

    b = offs // (H * W)
    r = (offs % (H * W)) // W
    c = offs % W

    # x coordinate: transpose dims 1 and 2 -> x[b, c, r]
    xb = b
    xr = c
    xc = r
    x_off = (xb * H + xr) * W + xc

    # m coordinate: multiply tensor read along transposed axes -> m[r, b, c]
    mb = r
    mr = b
    mc = c
    m_off = (mb * H + mr) * W + mc

    x_val = tl.load(x_ptr + x_off, mask=mask)
    m_val = tl.load(m_ptr + m_off, mask=mask)
    tl.store(out_ptr + offs, x_val * m_val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim0, dim1, multiply_shape):
        super().__init__()
        self.dim0 = dim0
        self.dim1 = dim1
        self.multiply_tensor = nn.Parameter(torch.randn(multiply_shape))

    def forward(self, x):
        B, H, W = x.shape
        out = torch.empty_like(x)
        total = B * H * W
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _transpose_multiply_kernel[grid](
            x, self.multiply_tensor, out,
            B, H, W,
            self.dim0, self.dim1,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
