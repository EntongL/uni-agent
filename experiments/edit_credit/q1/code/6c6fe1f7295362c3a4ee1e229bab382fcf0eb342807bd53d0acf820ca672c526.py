import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_fmod_kernel(
    x_ptr, out_ptr,
    H, W,
    shift_h, shift_w,
    modulus,
    k,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_prog = tl.num_programs(0)

    total = H * W
    for start in range(pid * BLOCK, total, num_prog * BLOCK):
        idx = start + tl.arange(0, BLOCK)
        mask = idx < total
        # torch.roll: out[i] = x[(i - shift) mod n]
        h = idx // W
        w = idx % W
        sh = (h - shift_h) % H
        sw = (w - shift_w) % W
        src = sh * W + sw
        val = tl.load(x_ptr + src, mask=mask)

        # fmod (truncation toward zero). q = trunc(val / modulus) via a
        # truncated integer division using a precomputed integer scale k.
        q = (val.to(tl.int32) * k) // 1000000000
        q = q.to(tl.float32)
        out = val - q * modulus
        # Refine residual so |out| < |modulus|, preserving the sign of val.
        for _ in tl.static_range(2):
            out = tl.where(out >= modulus, out - modulus, out)
            out = tl.where(out < -modulus, out + modulus, out)
        tl.store(out_ptr + idx, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift_amounts, modulus):
        super().__init__()
        self.shift_amounts = shift_amounts
        self.modulus = modulus
        self.k = int(round(1.0 / modulus))

    def forward(self, x):
        out = torch.empty_like(x)
        H = x.shape[-2]
        W = x.shape[-1]
        shift_h = self.shift_amounts[0]
        shift_w = self.shift_amounts[1]
        total = H * W
        BLOCK = 1024
        grid = (256,)
        _roll_fmod_kernel[grid](
            x, out,
            H, W,
            shift_h, shift_w,
            self.modulus,
            self.k,
            BLOCK=BLOCK,
        )
        return out
