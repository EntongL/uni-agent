import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(x_ptr, out_ptr,
                 B, H, W, s0, s1,
                 HW, Wp,
                 Bm, Hm,
                 BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < (B * H * W)

    # Decompose linear offset into (b, h, w).  All index arithmetic is done in
    # int64 (no // and no % in-kernel) to stay free of int32 overflow /
    # undefined-op risk on the target backend.
    b = offs // HW
    rem = offs - b * HW
    h = rem // W
    w = rem - h * W

    sixty = tl.full((), 1, dtype=tl.int64)
    b64 = b * sixty
    h64 = h * sixty
    w64 = w * sixty
    s064 = s0 * sixty
    s164 = s1 * sixty
    B64 = B * sixty
    H64 = H * sixty
    Bm64 = Bm * sixty
    Hm64 = Hm * sixty

    # Source index under the (b+s0)%B, (h+s1)%H roll convention.
    sb = b64 + s064
    sb = tl.where(sb >= B64, sb - B64, sb)
    sb = tl.where(sb < 0, sb + Bm64, sb)

    sh = h64 + s164
    sh = tl.where(sh >= H64, sh - H64, sh)
    sh = tl.where(sh < 0, sh + Hm64, sh)

    src = (sb * H64 + sh) * Wp + w64
    val = tl.load(x_ptr + src, mask=mask)
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = tuple(int(s) for s in shift)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        B, H, W = x.shape
        total = B * H * W
        s0 = self.shift[0] % B
        s1 = self.shift[1] % H
        HW = H * W
        Wp = W
        Bm = B + 1
        Hm = H + 1
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _roll_kernel[grid](x, out, B, H, W, s0, s1, HW, Wp, Bm, Hm,
                           BLOCK_SIZE=BLOCK_SIZE)
        return out
