import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _padflip_kernel(X, OUT,
                    B, C, H, W, HP, WP,
                    HW, CHT, CHTW, CHW,
                    HWP, CHTWP, CHTPW,
                    padval,
                    BLOCK_I: tl.constexpr, BLOCK_J: tl.constexpr):
    b = tl.program_id(0)
    t = tl.program_id(1)
    j = tl.program_id(2)
    n = t * (BLOCK_I * BLOCK_J) + tl.arange(0, BLOCK_I * BLOCK_J)
    off = n[:, None] + tl.arange(0, BLOCK_J)[None, :]

    rb = B - 1 - b
    c = off // (HP * WP)
    rem = off - c * (HP * WP)
    i = rem // WP
    jj = rem - i * WP
    rc = C - 1 - c
    sx = i - 2
    sy = jj - 2
    valid = (sx >= 0) & (sx < H) & (sy >= 0) & (sy < W)

    src = (rb * C + rc) * CHTW + sx * W + sy
    val = tl.load(X + src, mask=valid, other=0.0).to(tl.float32)
    val = tl.where(valid, val, padval)
    val = val.to(X.dtype.element_ty)

    dst = (b * C + c) * CHTWP + i * WP + jj
    smask = valid & (i < HP) & (jj < WP)
    tl.store(OUT + dst, val, mask=smask)


class ModelNew(nn.Module):
    def __init__(self, padding_value):
        super().__init__()
        self.padding_value = float(padding_value)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        HP = H + 4
        WP = W + 4
        out = torch.empty((B, C, HP, WP), device=x.device, dtype=x.dtype)
        HW = H * W
        CHT = C * H
        CHTW = C * HW
        CHW = C * H * W
        HWP = HP * WP
        CHTWP = C * HP * WP
        CHTPW = C * HP * WP
        BI = 16
        BJ = 256
        NTI = triton.cdiv(HP, BI)
        NTJ = triton.cdiv(WP, BJ)
        _padflip_kernel[(B, NTI, NTJ)](
            x, out, B, C, H, W, HP, WP,
            HW, CHT, CHTW, CHW, HWP, CHTWP, CHTPW,
            self.padding_value, BLOCK_I=BI, BLOCK_J=BJ)
        return out
