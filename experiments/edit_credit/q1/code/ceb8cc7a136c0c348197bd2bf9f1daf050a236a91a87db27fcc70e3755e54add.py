import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_linspace_kernel(
    x_ptr,
    out_ptr,
    H,
    W,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < (H * W)

    h = offs // W
    w = offs % W

    # torch.meshgrid(linspace(W), linspace(H)) with default indexing='ij':
    #   grid_x = linspace(W) broadcast along dim0 (rows) -> value depends on h
    #   grid_y = linspace(H) broadcast along dim1 (cols) -> value depends on w
    # torch.linspace(-1, 1, n): value = -1 + 2 * (i / (n - 1))
    gx = -1.0 + 2.0 * (h.to(tl.float32) / (W - 1).to(tl.float32))
    gy = -1.0 + 2.0 * (w.to(tl.float32) / (H - 1).to(tl.float32))
    scale = gx * gy

    x = tl.load(x_ptr + offs, mask=mask)
    # DIAGNOSTIC: out = x * (x * scale)  -> tests whether x-load + x-multiply is applied
    tl.store(out_ptr + offs, (x * (x * scale.to(x.dtype))).to(x.dtype), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, grid_shape):
        super().__init__()
        self.grid_shape = grid_shape

    def forward(self, x):
        H = self.grid_shape[0]
        W = self.grid_shape[1]
        out = torch.empty_like(x)
        total = H * W
        BLOCK = 256
        grid = (triton.cdiv(total, BLOCK),)
        _meshgrid_linspace_kernel[grid](x, out, H, W, BLOCK=BLOCK)
        return out
