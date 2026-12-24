import torch
import triton
import triton.language as tl


@triton.jit
def _triple_max_kernel(XP, XI, YP, OP, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    xp = tl.load(XP + offs, mask=mask)
    xi = tl.load(XI + offs, mask=mask)
    yp = tl.load(YP + offs, mask=mask)
    m1 = tl.maximum(xp, xi)
    m2 = tl.maximum(m1, yp)
    tl.store(OP + offs, m2, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shape_x, shape_y):
        super().__init__()
        self.x = torch.nn.Parameter(torch.randn(shape_x))
        self.y = torch.nn.Parameter(torch.randn(shape_y))

    def forward(self, x, y):
        xi = x.contiguous()
        yp = y.contiguous()
        xp = self.x
        N = xi.numel()
        out = torch.empty(N, device=xi.device, dtype=xi.dtype)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _triple_max_kernel[grid](xp, xi, yp, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(xi.shape)
