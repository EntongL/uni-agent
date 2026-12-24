import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(
    x_ptr, out_ptr,
    C, H, W, OH, OW,
    PL, PT,
    NBT,
    BS: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    nbt = tl.cdiv(OH * OW, BS)

    for t in range(pid, NBT, nprog):
        s = t * BS + tl.arange(0, BS)
        smask = s < (OH * OW)

        b = s // (C * OH * OW)
        rem = s % (C * OH * OW)
        c = rem // (OH * OW)
        hw = rem % (OH * OW)
        h2 = hw // OW
        w2 = hw % OW
        sh = h2 - PT
        sw = w2 - PL
        interior = (sh >= 0) & (sh < H) & (sw >= 0) & (sw < W)

        xoff = b * (C * H * W) + c * (H * W) + sh * W + sw
        val = tl.load(x_ptr + xoff, mask=interior & smask, other=0.0)
        sgn = tl.where(val > 0.0, 1.0, tl.where(val < 0.0, -1.0, 0.0))

        ooff = b * (C * OH * OW) + c * (OH * OW) + hw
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

        BS = 256
        NBT = triton.cdiv(B * C * OH * OW, BS)
        _pad_sign_kernel[(256,)](
            x, out,
            C, H, W, OH, OW,
            PL, PT,
            NBT,
            BS=BS,
        )
        return out
