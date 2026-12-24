import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_linspace_kernel(x_ptr, out_ptr, H, W, N, BLOCK: tl.constexpr):
    # Reference semantics (torch.meshgrid default indexing='ij'):
    #   lx = linspace(-1, 1, W)   (x-coord, varies along spatial axis 1 / W)
    #   ly = linspace(-1, 1, H)   (y-coord, varies along spatial axis 0 / H)
    #   out[i, j] = x[i, j] * lx[j] * ly[i]
    # x layout: (M, H, W), M = C * B (leading channels/batch flattened together).
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    hw = offs % (H * W)
    i = hw // W
    j = hw % W
    if H == 1:
        gy = tl.zeros_like(i, tl.float32)
    else:
        gy = -1.0 + (2.0 / (H - 1)) * i.to(tl.float32)
    if W == 1:
        gx = tl.zeros_like(j, tl.float32)
    else:
        gx = -1.0 + (2.0 / (W - 1)) * j.to(tl.float32)
    xval = tl.load(x_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, xval * gx * gy, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, grid_shape):
        super().__init__()
        self.grid_shape = grid_shape

    def forward(self, x):
        H = self.grid_shape[0]
        W = self.grid_shape[1]
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = 128
        grid = (triton.cdiv(N, BLOCK),)
        _meshgrid_linspace_kernel[grid](x, out, H, W, N, BLOCK=BLOCK)
        return out
