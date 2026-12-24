import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["sh_h", "sh_w"])
def _roll_fmod_kernel(
    x_ptr,
    out_ptr,
    H,
    W,
    sh_h,
    sh_w,
    modulus,
    stride_bh,
    stride_b,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    HW = H * W
    total = stride_b // stride_bh * HW
    nblocks = tl.cdiv(total, BLOCK)

    for block in range(pid, nblocks, tl.num_programs(0)):
        idx = block * BLOCK + tl.arange(0, BLOCK)
        mask = idx < total

        # out idx is the flat index over (batch, channel, h, w).
        out_hw = idx % HW
        plane = idx // HW
        out_h = out_hw // W
        out_w = out_hw % W

        # torch.roll(x, shifts=(sh_h, sh_w), dims=(-2, -1)):
        #   out[..., h, w] = in[..., (h - sh_h) % H, (w - sh_w) % W]
        in_h = (out_h - sh_h) % H
        in_w = (out_w - sh_w) % W

        flat_in = plane * stride_bh + in_h * W + in_w

        val = tl.load(x_ptr + flat_in, mask=mask, other=0.0)
        # torch.fmod is truncation-based (sign of dividend).
        # trunc(x) = floor(x) + 1 when x < 0 and x is not an integer.
        r = val / modulus
        q = tl.floor(r)
        neg = (r < 0) & (tl.floor(r) != r)
        q = q + tl.where(neg, 1, 0)
        res = val - q * modulus
        tl.store(out_ptr + idx, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift_amounts, modulus):
        super().__init__()
        self.shift_amounts = shift_amounts
        self.modulus = modulus

    def forward(self, x):
        out = torch.empty_like(x)
        H, W = x.shape[-2], x.shape[-1]
        sh_h = int(self.shift_amounts[0]) % H
        sh_w = int(self.shift_amounts[1]) % W
        stride_bh = x.stride(-2)
        stride_b = x.stride(0)
        BLOCK = 1024
        grid = (256,)
        _roll_fmod_kernel[grid](
            x,
            out,
            H,
            W,
            sh_h,
            sh_w,
            float(self.modulus),
            stride_bh,
            stride_b,
            BLOCK=BLOCK,
        )
        return out
