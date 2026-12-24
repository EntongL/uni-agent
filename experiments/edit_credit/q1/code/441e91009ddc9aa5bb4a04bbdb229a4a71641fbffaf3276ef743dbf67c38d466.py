import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _padflip_kernel(X, OUT,
                    B, C, H, W, HP, WP,
                    HWS, HPS,
                    padval,
                    BLOCK_I: tl.constexpr, BLOCK_J: tl.constexpr):
    b = tl.program_id(0)
    t = tl.program_id(1)
    j = tl.program_id(2)
    c = tl.arange(0, BLOCK_I)[:, None]
    ri = tl.arange(0, BLOCK_I)[:, None]
    rj = tl.arange(0, BLOCK_J)[None, :]
    oi = t * BLOCK_I + ri
    oj = j * BLOCK_J + rj

    rb = B - 1 - b
    rc = C - 1 - c
    sx = oi - 2
    sy = oj - 2
    valid = (sx >= 0) & (sx < H) & (sy >= 0) & (sy < W)

    src = rb * (C * HWS) + rc * HWS + sx * W + sy
    val = tl.load(X + src, mask=valid, other=0.0).to(tl.float32)
    val = tl.where(valid, val, padval)
    val = val.to(X.dtype.element_ty)

    obase = b * (C * HPS) + c * HPS
    smask = valid & (oi < HP) & (oj < WP)
    tl.store(OUT + obase + oi * WP + oj, val, mask=smask)


class ModelNew(nn.Module):
    def __init__(self, padding_value):
        super().__init__()
        self.padding_value = float(padding_value)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        HP = H + 4
        WP = W + 4
        out = torch.empty((B, C, HP, WP), device=x.device, dtype=x.dtype)
        HWS = H * W
        HPS = HP * WP
        BLOCK_I = 16
        BLOCK_J = 256
        NTI = triton.cdiv(HP, BLOCK_I)
        NTJ = triton.cdiv(WP, BLOCK_J)
        _padflip_kernel[(B, NTI, NTJ)](
            x, out, B, C, H, W, HP, WP, HWS, HPS, self.padding_value,
            BLOCK_I=BLOCK_I, BLOCK_J=BLOCK_J)
        return out
