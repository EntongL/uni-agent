import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_arange_relu_kernel(x_ptr, y_ptr, out_ptr,
                                 M, H, W,
                                 BLOCK_SIZE: tl.constexpr):
    """Reproduce the reference operator:
        grid_x, grid_y = meshgrid(arange(H), arange(W), indexing="ij")
        out = relu(x + grid_x); out = relu(y + grid_y)
    The second assignment overwrites the first, so the value that reaches the
    return is relu(y + grid_y).  A row-major flat offset encodes (b, c, h, w);
    grid_y depends only on w = offset % W.  x is kept in the signature for
    reference parity (the reference overwrites it before returning).
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < M

    w = offs % W                       # grid_y = arange(W) tiled across (B, C, H, :)
    y = tl.load(y_ptr + offs, mask=mask, other=0.0)

    grid_y = w.to(y.dtype)
    out = tl.maximum(y + grid_y, 0.0)  # relu(y + grid_y)

    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, device):
        super().__init__()
        self.device = device

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty_like(y)
        B, C, H, W = x.shape
        M = B * C * H * W
        BLOCK_SIZE = 256
        grid = (triton.cdiv(M, BLOCK_SIZE),)
        _meshgrid_arange_relu_kernel[grid](x, y, out, M, H, W,
                                           BLOCK_SIZE=BLOCK_SIZE)
        return out
