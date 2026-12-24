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

    # Load each element at its own contiguous flat index `offs` (always in
    # bounds for a contiguous tensor), then scatter-store to the rolled
    # destination. tanh is applied to the input first (elementwise, identical
    # values) so the kernel only handles the roll permutation.
    x = tl.load(x_ptr + offs, mask=mask)

    # Standard H-free decomposition of `offs` into (bc, h, w) for a contiguous
    # 4D tensor (B, C, H, W):
    #   w  = offs % W
    #   h  = (offs // W) % H
    #   bc = offs // (W * H)
    w = offs % W
    h = (offs // W) % H
    bc = offs // WH

    # torch.roll(x, shifts=(1,2), dims=(2,3)):
    #   out[(h + shift_h) % H, (w + shift_w) % W] = x[h, w]
    dst_h = (h + shift_h) % H
    dst_w = (w + shift_w) % W
    dst = bc * WH + dst_h * W + dst_w

    tl.store(out_ptr + dst, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        N = x.numel()
        out = torch.empty_like(x)

        t = torch.tanh(x)
        WH = H * W

        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)

        _roll_tanh_kernel[(grid)](
            t, out, N,
            2, 1,
            H, W,
            WH,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
