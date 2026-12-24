import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_abs_bias_kernel(Xp, Biasp, Op,
                         C, H, W, total_out,
                         HW, HWx2C,
                         BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_out

    # decompose output flat index over (N, C, H, W), W innermost
    w = offs % W
    t0 = offs // W
    h = t0 % H
    t1 = t0 // H
    c = t1 % C
    n = t1 // C                       # batch/channel-block coordinate

    # input x has shape (N, 2C, H, W); left half [:C], right half [C:]
    base_n = n * HWx2C                # HWx2C = (2*C)*H*W
    pos = h * W + w
    left_i = base_n + c * HW + pos
    right_i = base_n + (c + C) * HW + pos

    xl = tl.load(Xp + left_i, mask=mask)
    xr = tl.load(Xp + right_i, mask=mask)

    y = xl * tl.sigmoid(xr)           # GLU gating
    y = tl.abs(y)                     # abs
    b = tl.load(Biasp + c, mask=mask)  # bias shape (C,1,1) -> index by c
    out = y + b

    tl.store(Op + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.glu = nn.GLU(dim=1)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self._in_features = int(in_features)
        self._C = int(in_features) // 2

    def forward(self, x):
        N, F, H, W = x.shape
        C = F // 2
        HW = H * W
        HWx2C = (2 * C) * HW
        total_out = N * C * H * W

        out = torch.empty((N, C, H, W), device=x.device, dtype=x.dtype)

        x = x.contiguous()
        xb = x.reshape(-1)  # flat pointer source
        bias = self.bias.reshape(-1)  # (C,)

        BLOCK_SIZE = 512
        grid = (triton.cdiv(total_out, BLOCK_SIZE),)
        _glu_abs_bias_kernel[grid](
            xb, bias, out.reshape(-1),
            C, H, W, total_out, HW, HWx2C,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
