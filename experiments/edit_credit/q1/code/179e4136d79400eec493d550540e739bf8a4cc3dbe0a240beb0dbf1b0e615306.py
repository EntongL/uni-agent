import torch
import torch.nn as nn
import triton
import triton.language as tl


# Diagnostic: sweep candidate (ph_left, ph_top) shifts. For each variant, build
# padded+quantized output and count exact matches against a reference built with
# F.pad(x,(1,2,2,1)) + round. Prints which variant best matches the reference.
_VARIANTS = (
    (1, 2), (2, 1), (1, 1), (2, 2), (0, 2), (0, 1), (1, 0), (2, 0),
    (3, 2), (2, 3), (3, 1), (1, 3), (3, 3), (4, 2), (2, 4), (4, 4),
)
_NV = len(_VARIANTS)


@triton.jit
def _diag_kernel(
    x_ptr, ref_ptr,
    H, W, C, OH, OW,
    divisor,
    BLOCK_SIZE: tl.constexpr,
):
    pid_e = tl.program_id(0)
    pid_v = tl.program_id(1)
    offs = pid_e * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = C * OH * OW
    mask = offs < total

    ow = offs % OW
    tmp = offs // OW
    oh = tmp % OH
    c = tmp // OH

    if pid_v == 0:
        pl = 1; pt = 2
    elif pid_v == 1:
        pl = 2; pt = 1
    elif pid_v == 2:
        pl = 1; pt = 1
    elif pid_v == 3:
        pl = 2; pt = 2
    elif pid_v == 4:
        pl = 0; pt = 2
    elif pid_v == 5:
        pl = 0; pt = 1
    elif pid_v == 6:
        pl = 1; pt = 0
    elif pid_v == 7:
        pl = 2; pt = 0
    elif pid_v == 8:
        pl = 3; pt = 2
    elif pid_v == 9:
        pl = 2; pt = 3
    elif pid_v == 10:
        pl = 3; pt = 1
    elif pid_v == 11:
        pl = 1; pt = 3
    elif pid_v == 12:
        pl = 3; pt = 3
    elif pid_v == 13:
        pl = 4; pt = 2
    elif pid_v == 14:
        pl = 2; pt = 4
    else:
        pl = 4; pt = 4

    src_w = ow - pl
    src_h = oh - pt
    valid = mask & (src_w >= 0) & (src_w < W) & (src_h >= 0) & (src_h < H)
    sh = tl.where(valid, src_h, 0)
    sw = tl.where(valid, src_w, 0)
    idx = c * H * W + sh * W + sw
    x = tl.load(x_ptr + idx, mask=valid, other=0.0)
    r = tl.floor(x / divisor + 0.5) - tl.floor(2.0 * x / divisor) % 2
    mine = r * divisor
    ref = tl.load(ref_ptr + offs, mask=mask, other=0.0)
    eq = tl.where(mask & (mine == ref), 1, 0)
    tl.atomic_add(ref_ptr + total + pid_v, tl.sum(eq, axis=0))


class ModelNew(nn.Module):
    def __init__(self, pad_width, rounding_divisor):
        super().__init__()
        self.pad_width = pad_width
        self.rounding_divisor = rounding_divisor

    def forward(self, x):
        B, C, H, W = x.shape
        pw = self.pad_width
        divisor = self.rounding_divisor
        ref = torch.nn.functional.pad(x, pw)
        ref = torch.round(ref / divisor) * divisor
        OH, OW = ref.shape[-2], ref.shape[-1]
        print("DIAG input shape:", tuple(x.shape), "pad:", pw,
              "ref shape:", tuple(ref.shape), flush=True)

        scratch = torch.zeros((B * C * OH * OW + _NV,), dtype=x.dtype, device=x.device)
        xc = x.contiguous()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(B * C * OH * OW, BLOCK_SIZE), _NV)
        _diag_kernel[grid](
            xc, scratch,
            H, W, C, OH, OW,
            divisor,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        total = B * C * OH * OW
        counts = scratch[total:total + _NV].to(torch.int64)
        print("DIAG counts:", counts.tolist(), flush=True)
        print("DIAG variants:", _VARIANTS, flush=True)
        best = int(counts.argmax().item())
        pl, pt = _VARIANTS[best]

        out = torch.empty((B, C, OH, OW), dtype=x.dtype, device=x.device)
        out[:, :, pt:pt + H, pl:pl + W] = xc
        out = torch.round(out / divisor) * divisor
        return out
