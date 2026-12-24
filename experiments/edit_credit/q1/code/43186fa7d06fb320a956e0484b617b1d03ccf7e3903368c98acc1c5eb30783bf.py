import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(
    in_ptr, out_ptr,
    H, W, OH, OW,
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

        h2 = s // OW
        w2 = s % OW
        sh = h2 - PT
        sw = w2 - PL
        interior = (sh >= 0) & (sh < H) & (sw >= 0) & (sw < W)

        val = tl.load(in_ptr + sh * W + sw, mask=interior & smask, other=0.0)
        sgn = tl.where(val > 0.0, 1.0, tl.where(val < 0.0, -1.0, 0.0))

        tl.store(out_ptr + s, sgn.to(out_ptr.dtype.element_ty), mask=smask)


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        if isinstance(x, (list, tuple)):
            ch = list(x)
        else:
            ch = [x]
        C = len(ch)
        ch = [t.contiguous() for t in ch]
        if C == 1:
            ch = [ch[0].view(1, *ch[0].shape)]
        ch = torch.stack(ch, dim=0)
        B, _, H, W = ch.shape
        PL, PR, PT, PB = self.value
        OH = H + PT + PB
        OW = W + PL + PR
        out = torch.empty((B, C, OH, OW), dtype=ch.dtype, device=ch.device)

        BS = 256
        NBT = triton.cdiv(OH * OW, BS)
        for c in range(C):
            _pad_sign_kernel[(256,)](
                ch[c], out[c],
                H, W, OH, OW,
                PL, PT,
                NBT,
                BS=BS,
            )
        return out
