import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_multiply_kernel(x_ptr, m_ptr, out_ptr,
                               B, H, W,
                               dim0, dim1,
                               BLOCK_SIZE: tl.constexpr):
    # output (and multiply) tensor has shape (B, H, W) with dims named (0,1,2).
    # out[b, r, c] = transpose(x, dim0, dim1)[b, r, c] * m[b, r, c]
    #   = x[src_b, src_r, src_c] * m[b, r, c]
    # where src_{dim0} = r, src_{dim1} = c, and src of the untouched dim = b.
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < B * H * W

    b = offs // (H * W)
    r = (offs % (H * W)) // W
    c = offs % W

    # untouched output dimension (the one not in {dim0, dim1})
    tdim = 3 - dim0 - dim1

    # x coordinate along each of dims 0,1,2
    if dim0 == 0:
        xb = r
    elif dim1 == 0:
        xb = c
    else:
        xb = b
    if dim0 == 1:
        xr = r
    elif dim1 == 1:
        xr = c
    else:
        xr = b
    if dim0 == 2:
        xc = r
    elif dim1 == 2:
        xc = c
    else:
        xc = b

    # m coordinate along each of dims 0,1,2
    if tdim == 0:
        mb = b
        mr = r
        mc = c
    elif tdim == 1:
        mb = b
        mr = b
        mc = c
    else:
        mb = b
        mr = r
        mc = b

    x_off = (xb * H + xr) * W + xc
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
