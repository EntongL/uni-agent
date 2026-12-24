import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_view_as_real_kernel(Pp, Op, M, BLOCK_SIZE: tl.constexpr):
    # Pp is the contiguous float32 tensor (2M,) obtained from
    # x.view(B,H,W,2).contiguous().float(), so Pp[2*i]=re, Pp[2*i+1]=im for the
    # i-th complex element (row-major).  torch.view_as_real(exp(x)) is the
    # elementwise float32 exp of each half, i.e. out[2*i]=exp(Pp[2*i]),
    # out[2*i+1]=exp(Pp[2*i+1]).
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < M

    base = offs * 2
    re_in = tl.load(Pp + base, mask=mask)
    im_in = tl.load(Pp + base + 1, mask=mask)

    tl.store(Op + base, tl.exp(re_in), mask=mask)
    tl.store(Op + base + 1, tl.exp(im_in), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # x: complex64, shape (B, H, W)
        B, H, W = x.shape
        M = B * H * W

        # Reinterpret each complex64 element as its (real, imag) float32 pair
        # in a single contiguous float32 tensor.  This matches the real/imag
        # halves torch.view_as_real produces, in the same row-major order.
        p = x.view(B, H, W, 2).contiguous().float()
        p = p.reshape(-1)  # (2M,), contiguous

        out = torch.empty((2 * M,), dtype=torch.float32, device=x.device)

        BLOCK_SIZE = 256
        grid = (triton.cdiv(M, BLOCK_SIZE),)
        _exp_view_as_real_kernel[grid](p, out, M, BLOCK_SIZE=BLOCK_SIZE)

        # reshape to (B, H, W, 2) to match torch.view_as_real output
        return out.view(B, H, W, 2)
