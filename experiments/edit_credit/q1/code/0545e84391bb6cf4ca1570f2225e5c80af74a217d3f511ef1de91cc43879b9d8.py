import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_view_as_real_kernel(Xp, Op,
                             M, K,
                             BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < M

    # Load complex64 as two contiguous float32 halves: real then imag.
    # Each complex element occupies 2 float32 slots.
    # For element index e (0..M-1): real at 2e, imag at 2e+1.
    re_off = offs * 2
    im_off = offs * 2 + 1

    re_in = tl.load(Xp + re_off, mask=mask, other=0.0)
    im_in = tl.load(Xp + im_off, mask=mask, other=0.0)

    # complex exp: exp(re + i*im) = exp(re) * (cos(im) + i*sin(im))
    mag = tl.exp(re_in)
    re_out = mag * tl.cos(im_in)
    im_out = mag * tl.sin(im_in)

    # Output: float32, shape (M, 2). Element e -> rows e, cols 0/1.
    # Layout: out[2e] = re_out, out[2e+1] = im_out (contiguous C-order of (M,2)).
    tl.store(Op + re_off, re_out, mask=mask)
    tl.store(Op + im_off, im_out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # x: complex64, shape (B, H, W)
        B, H, W = x.shape
        M = B * H * W
        x = x.contiguous()

        out = torch.empty((M, 2), dtype=torch.float32, device=x.device)

        BLOCK_SIZE = 256
        grid = (triton.cdiv(M, BLOCK_SIZE),)
        _exp_view_as_real_kernel[grid](x, out, M, W, BLOCK_SIZE=BLOCK_SIZE)

        # reshape back to (B, H, W, 2) to match torch.view_as_real output
        out = out.view(B, H, W, 2)
        return out
