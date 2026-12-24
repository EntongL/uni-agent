import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_arange_relu_kernel(X, Y, OUT,
                                 N, C, H, W,
                                 BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < (N * C * H * W)

    # Decompose linear index into (n, c, h, w)
    w = offs % W
    h = (offs // W) % H
    c = (offs // (W * H)) % C

    x = tl.load(X + offs, mask=mask)
    y = tl.load(Y + offs, mask=mask)

    # grid_x = c (row index), grid_y = w (col index)
    out = x + y + c.to(x.dtype) + w.to(x.dtype)
    out = tl.maximum(out, tl.zeros((), dtype=x.dtype))

    tl.store(OUT + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, device):
        super().__init__()
        self.device = device

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        N, C, H, W = x.shape
        out = torch.empty_like(x)

        total = N * C * H * W
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)

        _meshgrid_arange_relu_kernel[grid](
            x, y, out,
            N, C, H, W,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
