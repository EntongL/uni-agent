import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_tanh_kernel(x_ptr, out_ptr, N,
                      shift_w, shift_h,
                      H, W,
                      WH,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    # offs enumerates the output (rolled) tensor positions in contiguous
    # order.  For an output element at logical (b, c, h, w):
    #   w  = offs % W
    #   h  = (offs // W) % H
    #   bc = offs // (W * H)
    # torch.roll(x, shifts=(1,2), dims=(2,3)) gives  out[h, w] = x[(h-1)%H, (w-2)%W]
    # so the source element sits at logical (b, c, (h-1)%H, (w-2)%W) with flat
    # index  src = bc*(W*H) + ((h-1)%H)*W + ((w-2)%W).
    w = offs % W
    h = (offs // W) % H
    bc = offs // WH

    src_h = (h - shift_h) % H
    src_w = (w - shift_w) % W
    src = bc * WH + src_h * W + src_w

    # Load the source element (a permutation of the same contiguous indices,
    # always in bounds), apply tanh, and store at the output position.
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

        WH = H * W

        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)

        _roll_tanh_kernel[(grid)](
            x, out, N,
            2, 1,
            H, W,
            WH,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
