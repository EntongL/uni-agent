import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_arange_relu_kernel(x_ptr, y_ptr, out_ptr,
                                  N, C, H, W,
                                  BLOCK: tl.constexpr):
    # Each program handles one (n, c) slice of the HxW plane.
    pid = tl.program_id(0)
    n = pid // C
    c = pid % C

    # base offset for this (n, c) plane: n * C * H * W + c * H * W
    base = n * C * H * W + c * H * W

    # tile over H x W
    for h0 in range(0, H, BLOCK):
        for w0 in range(0, W, BLOCK):
            h = h0 + tl.arange(0, BLOCK)
            w = w0 + tl.arange(0, BLOCK)
            mask = (h < H) & (w < W)
            # element offset within plane: h * W + w
            idx = base + h * W + w
            xv = tl.load(x_ptr + idx, mask=mask, other=0.0)
            yv = tl.load(y_ptr + idx, mask=mask, other=0.0)
            # grid_x = h (arange over dim 2), grid_y = w (arange over dim 3)
            result = yv + w
            result = tl.maximum(result, 0.0)
            tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, device):
        super(ModelNew, self).__init__()
        self.device = device

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        N, C, H, W = x.shape
        out = torch.empty_like(y)
        BLOCK = 32
        grid = (N * C,)
        _meshgrid_arange_relu_kernel[grid](
            x, y, out, N, C, H, W,
            BLOCK=BLOCK,
        )
        return out
