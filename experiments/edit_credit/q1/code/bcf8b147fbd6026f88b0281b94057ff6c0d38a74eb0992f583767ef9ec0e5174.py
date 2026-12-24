import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_fmod_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    shift_h,
    shift_w,
    modulus,
    stride_b,
    stride_c,
    stride_h,
    stride_w,
    H,
    W,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    for start in range(pid, n_elements, npg * BLOCK):
        idx = start + tl.arange(0, BLOCK)
        mask = idx < n_elements

        # linear index -> (b, c, h, w)
        rem = idx % W
        w = rem
        h = (idx // W) % H
        c = (idx // (W * H)) % 3
        b = idx // (W * H * 3)

        # rolled source position (torch.roll wraps)
        src_h = (h - shift_h) % H
        src_w = (w - shift_w) % W

        src_idx = ((b * 3 + c) * H + src_h) * W + src_w
        val = tl.load(x_ptr + src_idx, mask=mask)
        val = val - tl.floor(val / modulus) * modulus
        tl.store(out_ptr + idx, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift_amounts, modulus):
        super().__init__()
        self.shift_amounts = shift_amounts
        self.modulus = modulus

    def forward(self, x):
        out = torch.empty_like(x)
        B, C, H, W = x.shape
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _roll_fmod_kernel[grid](
            x,
            out,
            n_elements,
            self.shift_amounts[0],
            self.shift_amounts[1],
            self.modulus,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            x.stride(3),
            H,
            W,
            BLOCK=BLOCK,
        )
        return out
