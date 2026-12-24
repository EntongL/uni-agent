import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_fmod_kernel(
    x_ptr,
    out_ptr,
    H,
    W,
    shift_h,
    shift_w,
    modulus,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    n_elem = H * W

    # output[h, w] = input[(h - shift_h) % H, (w - shift_w) % W]
    for start in range(pid, n_elem, tl.num_programs(0)):
        idx = start + tl.arange(0, BLOCK)
        mask = idx < n_elem

        h = idx // W
        w = idx % W

        sh = (h - shift_h) % H
        sw = (w - shift_w) % W

        src = sh * W + sw
        vals = tl.load(x_ptr + src, mask=mask)

        # torch.fmod: result = a - trunc(a/b)*b, sign of result = sign of a.
        # Compute the quotient via multiply by 1/modulus (avoid fp division),
        # then truncate toward zero by abs + floor + re-sign.
        rcp = 1.0 / modulus
        qf = tl.math.floor(tl.abs(vals) * rcp).to(tl.float32)
        mag = tl.abs(vals) - qf * modulus
        res = tl.where(vals < 0, -mag, mag)
        tl.store(out_ptr + idx, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift_amounts, modulus):
        super().__init__()
        self.shift_amounts = shift_amounts
        self.modulus = modulus

    def forward(self, x):
        out = torch.empty_like(x)
        H = x.shape[-2]
        W = x.shape[-1]
        shift_h = self.shift_amounts[0]
        shift_w = self.shift_amounts[1]
        n_elem = H * W
        BLOCK = 256
        grid = (256,)
        _roll_fmod_kernel[grid](
            x,
            out,
            H,
            W,
            shift_h,
            shift_w,
            self.modulus,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
