import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_addcmul_kernel(
    x_ptr, w_ptr, out_ptr,
    B, C, H, W, Hp, Wp,
    PH, PW,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    r = tl.full((BLOCK_SIZE,), 0, tl.int32)
    s = tl.full((BLOCK_SIZE,), 0, tl.int32)
    t = tl.full((BLOCK_SIZE,), 0, tl.int32)
    u = tl.full((BLOCK_SIZE,), 0, tl.int32)
    v = tl.full((BLOCK_SIZE,), 0, tl.int32)

    r = tl.where(offs >= 0, offs // (C * Hp * Wp), r)
    t = tl.where(offs >= 0, offs % (C * Hp * Wp), t)
    c = tl.where(offs >= 0, t // (Hp * Wp), c)
    u = tl.where(offs >= 0, t % (Hp * Wp), u)
    hp = tl.where(offs >= 0, u // Wp, hp)
    wp = tl.where(offs >= 0, u % Wp, wp)

    in_h = hp - PH
    in_w = wp - PW
    inside = (in_h >= 0) & (in_h < H) & (in_w >= 0) & (in_w < W)

    w = tl.load(w_ptr + offs, mask=mask, other=0.0)
    x = tl.load(x_ptr + ((r * C + c) * H + in_h) * W + in_w,
                mask=mask & inside, other=0.0)

    out = x + w * x
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width, pad_height, value, input_shape, weight_shape):
        super().__init__()
        self.pad_width = pad_width
        self.pad_height = pad_height
        self.value = value
        self.weight = nn.Parameter(torch.randn(weight_shape))

    def forward(self, x):
        B, C, H, W = x.shape
        Hp = H + 2 * self.pad_height
        Wp = W + 2 * self.pad_width
        N = B * C * Hp * Wp
        out = torch.empty((B, C, Hp, Wp), dtype=x.dtype, device=x.device)

        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _pad_addcmul_kernel[grid](
            x, self.weight, out,
            B, C, H, W, Hp, Wp,
            self.pad_height, self.pad_width,
            N,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
