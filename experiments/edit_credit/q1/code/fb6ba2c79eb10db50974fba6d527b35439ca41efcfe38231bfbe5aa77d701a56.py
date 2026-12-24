import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_xor_kernel(X, OTHER, OUT,
                     B, H, W,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < (H * W)
    HW = H * W

    xp = X + (pid * HW + offs)
    x0 = tl.load(xp, mask=mask, other=1.0)
    x1 = tl.load(xp + HW, mask=mask, other=1.0)
    x2 = tl.load(xp + 2 * HW, mask=mask, other=1.0)
    prod = x0 * x1 * x2

    o = tl.load(OTHER + offs, mask=mask)

    a = prod.to(tl.int64)
    b = o.to(tl.int64)

    s = a + b
    d = a - b
    and_i = (s - d) // 2
    xr = s - 2 * and_i

    res = xr.to(tl.float32)

    op = OUT + (pid * HW + offs)
    tl.store(op, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty((B, 1, H, W), dtype=torch.float32, device=x.device)
        _prod_xor_kernel[(B,)](
            x, self.other, out, B, H, W,
            BLOCK_SIZE=triton.next_power_of_2(HW),
        )
        return out
