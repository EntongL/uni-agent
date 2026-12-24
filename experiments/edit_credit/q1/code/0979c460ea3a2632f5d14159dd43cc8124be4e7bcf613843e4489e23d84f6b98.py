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

    # x is contiguous (B, C, H, W); each (batch, channel) pair owns a WH = H*W
    # plane.  offs enumerates output positions in contiguous order, so
    #   bc = offs // WH          (batch * C + channel)
    #   h  = (offs % WH) // W
    #   w  = offs % W
    # torch.roll(x, shifts=(1, 2), dims=(2, 3)) rolls dim 2 (height) by +1 and
    # dim 3 (width) by +2, i.e.  out[h, w] = x[(h-1)%H, (w-2)%W]  with batch and
    # channel held fixed.  The source element therefore sits at
    #   src = bc*WH + ((h-shift_h)%H)*W + ((w-shift_w)%W).
    # This keeps every channel in its own plane (no channel collapse) and is a
    # permutation of the WH in-plane indices, so every src stays within
    # [0, N) and the gather needs no extra masking.
    bc = offs // WH
    r = offs - bc * WH
    w = r % W
    h = r // W

    src = bc * WH + (h - shift_h) % H * W + (w - shift_w) % W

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
