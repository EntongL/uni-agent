import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_linspace_kernel(Xp, Op, H, W, B, R: tl.constexpr, C: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * R + tl.arange(0, R)
    cn = pid_n * C + tl.arange(0, C)
    rm = rm[:, None]
    cn = cn[None, :]

    gx = -1.0 + 2.0 * rm / (H - 1)
    gy = -1.0 + 2.0 * cn / (W - 1)

    for b in tl.range(0, B):
        base = b * (H * W) + rm * W + cn
        x = tl.load(Xp + base)
        out = x * gx * gy
        tl.store(Op + base, out)


def _meshgrid_linspace(x, H, W):
    B = x.numel() // (H * W)
    out = torch.empty_like(x)
    R = 16
    C = 16
    grid = (triton.cdiv(H, R), triton.cdiv(W, C))
    _meshgrid_linspace_kernel[grid](x, out, H, W, B, R, C)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self, grid_shape):
        super().__init__()
        self.grid_shape = grid_shape

    def forward(self, x):
        H, W = self.grid_shape
        return _meshgrid_linspace(x, H, W)
