import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(X, Out, B, C, H, W, H2, W2,
                     pt, pb, pl, pr,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    total = B * C * H2 * W2

    for base in range(pid * BLOCK_SIZE, total, npg * BLOCK_SIZE):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < total

        # unpack out linear index: ((((b*C + c)*H2 + h)*W2 + w)
        w = offs % W2
        hw = offs // W2
        h = hw % H2
        chw = hw // H2
        c = chw % C
        b = chw // C

        # valid region of the padded output: h in [pt, pt+H), w in [pl, pl+W)
        ci = c * H * W
        wi = (h - pt) * W + (w - pl)
        in_off = b * (C * H * W) + ci + wi

        valid = mask & (h >= pt) & (h < pt + H) & (w >= pl) & (w < pl + W)

        val = tl.load(X + in_off, mask=valid, other=0.0)
        s = tl.where(val > 0, 1.0, tl.where(val < 0, -1.0, 0.0))
        tl.store(Out + offs, s, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        # torch.nn.functional.pad 4-element pad = (left, right, top, bottom)
        l, r, t, btm = self.value
        pt, pb, pl, pr = t, btm, l, r
        H2 = H + pt + pb
        W2 = W + pl + pr
        out = torch.empty((B, C, H2, W2), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 2048
        NUM_PROGRAMS = 256
        _pad_sign_kernel[(NUM_PROGRAMS,)](
            x, out, B, C, H, W, H2, W2, pt, pb, pl, pr,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
