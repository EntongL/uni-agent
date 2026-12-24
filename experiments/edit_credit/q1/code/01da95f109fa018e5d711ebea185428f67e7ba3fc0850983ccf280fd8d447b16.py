import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_view_as_real_kernel(Xp, Op,
                             M,
                             BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < M

    # X is the complex64 tensor viewed as float32 (B,H,W,2):
    #   Xp[2e]   = real part of element e
    #   Xp[2e+1] = imag part of element e
    # Use tl.where (NOT other=) to avoid the tl.load scalar-overload pitfall.
    re_in = tl.where(mask, tl.load(Xp + offs * 2), 0.0)
    im_in = tl.where(mask, tl.load(Xp + offs * 2 + 1), 0.0)

    # complex exp: exp(re + i*im) = exp(re) * (cos(im) + i*sin(im))
    mag = tl.exp(re_in)
    re_out = mag * tl.cos(im_in)
    im_out = mag * tl.sin(im_in)

    # Output float32 (B,H,W,2): out[2e]=re_out, out[2e+1]=im_out
    tl.store(Op + offs * 2, re_out, mask=mask)
    tl.store(Op + offs * 2 + 1, im_out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # x: complex64, shape (B, H, W)
        B, H, W = x.shape
        M = B * H * W
        x = x.contiguous()

        # reinterpret complex64 memory as float32 (B, H, W, 2)
        xf = x.view(torch.float32)

        out = torch.empty((M, 2), dtype=torch.float32, device=x.device)

        BLOCK_SIZE = 256
        grid = (triton.cdiv(M, BLOCK_SIZE),)
        _exp_view_as_real_kernel[grid](xf, out, M, BLOCK_SIZE=BLOCK_SIZE)

        # reshape back to (B, H, W, 2) to match torch.view_as_real output
        out = out.view(B, H, W, 2)
        return out
