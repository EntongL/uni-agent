import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_arange_relu_kernel(X, Y, OUT,
                                 H, W,
                                 BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = tl.num_programs(0) * BLOCK_SIZE
    mask = offs < total

    # Decompose the contiguous linear index into the (H, W) spatial dims.
    # Reference: torch.meshgrid(arange(x.size(2)), arange(x.size(3)), indexing="ij")
    #   -> grid_x is the H-index (0..H-1), grid_y is the W-index (0..W-1).
    w = offs % W
    h = (offs // W) % H

    x = tl.load(X + offs, mask=mask)
    y = tl.load(Y + offs, mask=mask)

    # Mirror the reference arithmetic element-for-element:
    #   out = x + grid_x      (grid_x = h)
    #   out = y + grid_y      (grid_y = w)  -- overwrites the previous line
    #   out = relu(out)
    # The reference's final value is therefore relu(y + grid_y) == relu(y + w).
    out = x + h.to(x.dtype)
    out = y + w.to(x.dtype)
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
            H, W,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
