import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(
    x_ptr, out_ptr,
    C, H, W, OH, OW,
    PL, PT,
    NS: tl.constexpr,
):
    pid_bc = tl.program_id(0)
    pid_s = tl.program_id(1)
    b = pid_bc // C
    c = pid_bc % C

    k = tl.arange(0, NS)
    s = pid_s * NS + k
    smask = s < (OH * OW)

    h2 = s // OW
    w2 = s % OW
    sh = h2 - PT
    sw = w2 - PL
    interior = (sh >= 0) & (sh < H) & (sw >= 0) & (sw < W)

    xoff = b * (C * H * W) + c * (H * W) + sh * W + sw
    val = tl.load(x_ptr + xoff, mask=interior & smask, other=0.0)
    sgn = tl.where(val > 0.0, 1.0, tl.where(val < 0.0, -1.0, 0.0))

    ooff = b * (C * OH * OW) + c * (OH * OW) + h2 * OW + w2
    tl.store(out_ptr + ooff, sgn.to(out_ptr.dtype.element_ty), mask=smask)


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        B, C, H, W = x.shape
        PL, PR, PT, PB = self.value
        OH = H + PT + PB
        OW = W + PL + PR
        out = torch.empty((B, C, OH, OW), dtype=x.dtype, device=x.device)
        x = x.contiguous()

        NS = 256
        grid = (B * C, triton.cdiv(OH * OW, NS))
        _pad_sign_kernel[grid](
            x, out,
            C, H, W, OH, OW,
            PL, PT,
            NS,
        )
        return out
