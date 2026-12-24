import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(X, OUT,
                        N, M, L, H, W, SHIFT,
                        C: tl.constexpr, KH: tl.constexpr, KW: tl.constexpr,
                        BLOCK_L: tl.constexpr, BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    l0 = pid * BLOCK_L
    e = l0 + tl.arange(0, BLOCK_L)          # [BL]  global (n,l) index
    mask_e = e < (N * L)
    n = e // L                              # [BL]
    l = e % L                               # [BL]
    i = (l // W)[:, None]                   # [BL,1]
    j = (l % W)[:, None]                    # [BL,1]

    c = tl.arange(0, BLOCK_C)               # [BC]
    mask_c = c < M
    ci = (c // (KH * KW))[None, :]          # [1,BC]
    rem = c % (KH * KW)
    ki = (rem // KW)[None, :]               # [1,BC]
    kj = (rem % KW)[None, :]                # [1,BC]

    # out[n, ci,ki,kj, i, j] = x[n, ci, (i+ki-shift)%H, (j+kj-shift)%W]
    sr = (i + ki - SHIFT) % H               # [BL,BC]
    sc = (j + kj - SHIFT) % W               # [BL,BC]

    # 2-D pointer: [BL,BC]; per-element 3-D addressing (masked load)
    base = X + (n[:, None] * C + ci) * (H * W)   # [BL,BC]
    src = base + sr * W + sc                     # [BL,BC]

    m2 = mask_e[:, None] & mask_c[None, :]       # [BL,BC]
    val = tl.load(src, mask=m2, other=0.0)

    out = n[:, None] * (M * L) + c[None, :] * L + l[:, None]   # [BL,BC]
    tl.store(OUT + out, val, mask=m2)


class ModelNew(nn.Module):
    def __init__(self, shift_amount, batch_size, input_channels, kernel_size, height, width):
        super().__init__()
        self.shift_amount = shift_amount
        self.batch_size = batch_size
        self.input_channels = input_channels
        self.kernel_size = kernel_size
        self.height = height
        self.width = width

    def forward(self, x):
        N, C, H, W = x.shape
        KH, KW = self.kernel_size
        shift = self.shift_amount
        # framework unfold spatial length = (H-KH+1)*(W-KW+1)
        Hs = H - KH + 1
        Ws = W - KW + 1
        L = Hs * Ws
        M = C * KH * KW

        out = torch.empty((N, M, L), dtype=x.dtype, device=x.device)

        BLOCK_L = 64
        BLOCK_C = 32
        grid = (triton.cdiv(N * L, BLOCK_L),)
        _roll_unfold_kernel[grid](x, out, N, M, L, H, W, shift,
                                  C=C, KH=KH, KW=KW,
                                  BLOCK_L=BLOCK_L, BLOCK_C=BLOCK_C)
        return out
