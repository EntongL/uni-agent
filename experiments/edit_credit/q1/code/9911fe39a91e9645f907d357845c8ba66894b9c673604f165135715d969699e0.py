import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _c_fmod(val, modulus):
    # C-style fmod (truncation toward zero), sign of result = sign of val.
    # fmod(a, b) = a - b * trunc(a/b); trunc(x) = floor(x + 0.5*sign(x)).
    s = tl.where(val >= 0, 1.0, -1.0)
    q = tl.math.floor(val / modulus + 0.5 * s)
    return val - q * modulus


@triton.jit
def _roll_fmod_kernel(
    x_ptr, out_ptr,
    H, W,
    shift_h, shift_w,
    modulus,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = H * W

    for start in range(pid * BLOCK, total, nprog * BLOCK):
        idx = start + tl.arange(0, BLOCK)
        mask = idx < total

        oh = idx // W
        ow = idx % W

        ih = (oh - shift_h) % H
        iw = (ow - shift_w) % W

        src = (ih * W + iw).to(tl.int64)
        val = tl.load(x_ptr + src, mask=mask)
        res = _c_fmod(val, modulus)
        tl.store(out_ptr + idx.to(tl.int64), res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift_amounts, modulus):
        super().__init__()
        self.shift_amounts = shift_amounts
        self.modulus = modulus

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        ndim = x.dim()
        if ndim == 4:
            B, C, H, W = x.shape
        elif ndim == 3:
            B, H, W = x.shape
            C = 1
        else:
            B, C, H, W = x.shape
        shift_h = self.shift_amounts[0]
        shift_w = self.shift_amounts[1]

        total = H * W
        BLOCK = 1024
        nprog = min(256, triton.cdiv(total, BLOCK))
        grid = (nprog,)
        _roll_fmod_kernel[grid](
            x, out, H, W, shift_h, shift_w, self.modulus,
            BLOCK=BLOCK, num_warps=4,
        )
        if ndim == 3:
            out = out.reshape(B, H, W)
        return out
