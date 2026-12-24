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
    sh_h,
    sh_w,
    modulus,
    stride_bh,
    stride_b,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    total = H * W
    nblocks = tl.cdiv(total, BLOCK)

    for block in range(pid, nblocks, tl.num_programs(0)):
        idx = block * BLOCK + tl.arange(0, BLOCK)
        mask = idx < total

        out_h = idx // W
        out_w = idx % W
        # torch.roll(x, shifts=(sh_h, sh_w), dims=(-2, -1)):
        # last dim rolls by sh_h, second-to-last rolls by sh_w.
        in_h = (out_h - sh_w) % H
        in_w = (out_w - sh_h) % W

        b = out_h // H
        c = out_h % H
        flat_in = b * stride_b + c * stride_bh + in_h * W + in_w

        val = tl.load(x_ptr + flat_in, mask=mask, other=0.0)
        q = tl.floor(val / modulus)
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
        sh_h = torch.tensor(int(self.shift_amounts[0]) % H, dtype=torch.int32)
        sh_w = torch.tensor(int(self.shift_amounts[1]) % W, dtype=torch.int32)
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
