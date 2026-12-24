import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _roll_tanh_kernel(X, Y, H, W, HW, total, pad, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    # real (valid) flat index; out-of-range lanes map to a dummy index 0
    idx = tl.where(offs < total, offs, 0)

    # decompose flat index into outer (B,C) slice and within-slice (H,W) position
    outer = idx // HW
    within = idx % HW
    k = within // W
    l = within % W
    # source position after torch.roll(shifts=(1,2), dims=(2,3)):
    # out[i,j,k,l] = x[i, j, (k-1) mod H, (l-2) mod W]
    src_k = (k - 1) % H
    src_l = (l - 2) % W
    src_off = outer * HW + src_k * W + src_l

    xval = tl.load(X + src_off).to(tl.float32)
    yval = libdevice.tanh(xval).to(Y.dtype.element_ty)

    # store only real positions; dummy lanes write into the trailing padding
    tl.store(Y + offs, yval)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        H = x.shape[-2]
        W = x.shape[-1]
        HW = H * W
        total = x.numel()
        BLOCK_SIZE = 1024

        # pad the flat index space so the grid is an exact multiple of BLOCK_SIZE
        padded = triton.cdiv(total, BLOCK_SIZE) * BLOCK_SIZE
        y = torch.empty((padded,), dtype=x.dtype, device=x.device)
        _roll_tanh_kernel[(padded // BLOCK_SIZE,)](
            x, y, H, W, HW, total, padded, BLOCK_SIZE=BLOCK_SIZE
        )
        return y[:total].view(x.shape)
