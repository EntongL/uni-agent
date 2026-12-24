import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_arange_relu_kernel(x_ptr, y_ptr, out_ptr,
                                 M, C, H, W,
                                 BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < M

    c = (offs // (H * W)) % C
    h = (offs // W) % H
    w = offs % W

    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + offs, mask=mask, other=0.0)

    # grid_x = arange(H) over dim2, grid_y = arange(W) over dim3 (indexing="ij")
    # out = relu(x + grid_x); out = relu(y + grid_y)
    gx = tl.broadcast_to(h, (BLOCK_SIZE,)).to(x.dtype)
    gy = tl.broadcast_to(w, (BLOCK_SIZE,)).to(x.dtype)

    t1 = x + gx
    t2 = y + gy
    out = tl.maximum(t2, 0.0)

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
        _meshgrid_arange_relu_kernel[grid](x, y, out, M, C, H, W,
                                           BLOCK_SIZE=BLOCK_SIZE)
        return out
