import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_tanh_kernel(x_ptr, out_ptr, N,
                      H, W,
                      shift_w, shift_h,
                      sb, sc, sh, sw,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    # Decompose flat (contiguous) index over 4D tensor (B, C, H, W) using
    # strides so the kernel is independent of the actual H value.
    w = offs % sw
    t1 = offs // sw            # over B*C*H
    h = t1 % sh
    t2 = t1 // sh              # over B*C
    c = t2 % sc
    b = t2 // sc

    # torch.roll(x, shifts=(1,2), dims=(2,3)):
    #   out[h, w] = x[(h - shift_h) % H, (w - shift_w) % W]
    src_h = (h - shift_h) % H
    src_w = (w - shift_w) % W

    src = b * sb + c * sc + src_h * sh + src_w * sw
    x = tl.load(x_ptr + src, mask=mask)
    y = tl.math.tanh(x)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        N = x.numel()
        out = torch.empty_like(x)

        sw, sh, sc, sb = x.stride()

        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)

        _roll_tanh_kernel[(grid)](
            x, out, N,
            H, W,
            2, 1,
            sb, sc, sh, sw,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
