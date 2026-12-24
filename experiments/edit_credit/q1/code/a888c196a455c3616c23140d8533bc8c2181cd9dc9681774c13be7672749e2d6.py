import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(
    x_ptr, out_ptr,
    N, C, H, W, OH, OW,
    PT, PB, PL, PR,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    rem = offs % (C * OH * OW)
    h = rem // OW
    w = rem % OW

    src_h = h - PT
    src_w = w - PL
    inb = (src_h >= 0) & (src_h < H) & (src_w >= 0) & (src_w < W)

    val = tl.load(x_ptr + offs, mask=m & inb, other=0.0)
    sgn = tl.where(val > 0, 1, tl.where(val < 0, -1, 0))
    tl.store(out_ptr + offs, sgn, mask=m)


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        PL, PR, PT, PB = self.value
        OH = H + PT + PB
        OW = W + PL + PR
        out = torch.empty((B, C, OH, OW), dtype=x.dtype, device=x.device)

        BLOCK = 1024
        n = B * C * OH * OW
        grid = (n // BLOCK + (1 if (n % BLOCK) else 0),)
        _pad_sign_kernel[grid](
            x, out,
            n, C, H, W, OH, OW,
            PT, PB, PL, PR,
            BLOCK=BLOCK,
        )
        return out.reshape(B, C, OH, OW)
