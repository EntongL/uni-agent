import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_addcmul_kernel(
    x_ptr, w_ptr, out_ptr,
    N, C, H, W, Hp, Wp,
    PW, PH, value,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = N * C * Hp * Wp
    mask = offs < total

    w = offs % Wp
    t = offs // Wp
    h = t % Hp
    t2 = t // Hp
    c = t2 % C
    n = t2 // C

    in_h = h - PH
    in_w = w - PW
    valid = (in_h >= 0) & (in_h < H) & (in_w >= 0) & (in_w < W)

    xp = tl.where(valid, 0.0, value)
    xp = tl.where(valid, tl.load(x_ptr + n * (C * H * W) + c * (H * W) + in_h * W + in_w, mask=mask), xp)

    wt = tl.load(w_ptr + offs, mask=mask, other=0.0)

    # torch.addcmul(xp, wt, xp) == xp + wt * xp == xp * (1 + wt)
    out = xp + wt * xp
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width, pad_height, value, input_shape, weight_shape):
        super().__init__()
        self.pad_width = pad_width
        self.pad_height = pad_height
        self.value = value
        self.weight = nn.Parameter(torch.randn(weight_shape))
        self._input_shape = input_shape
        self._weight_shape = weight_shape

    def forward(self, x):
        N, C, H, W = x.shape
        Hp = H + 2 * self.pad_height
        Wp = W + 2 * self.pad_width
        out = torch.empty((N, C, Hp, Wp), dtype=x.dtype, device=x.device)
        total = N * C * Hp * Wp
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _pad_addcmul_kernel[grid](
            x, self.weight, out,
            N, C, H, W, Hp, Wp,
            self.pad_width, self.pad_height, self.value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
