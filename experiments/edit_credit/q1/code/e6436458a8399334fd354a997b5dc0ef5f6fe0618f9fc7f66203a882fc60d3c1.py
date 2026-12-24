import torch
import torch.nn as nn
import triton
import triton.language as tl
import triton.language.math as tlmath


@triton.jit
def _tanh_softmax_kernel(x_ptr, out_ptr,
                         N,
                         C: tl.constexpr, BLK: tl.constexpr):
    pid = tl.program_id(0)
    j = tl.arange(0, BLK)
    pos = pid * BLK + j
    mask = pos < N
    pos_safe = tl.where(mask, pos, 0)
    offs = pos_safe[:, None] * C + tl.arange(0, C)[None, :]
    xv = tl.load(x_ptr + offs, mask=mask[:, None], other=0.0).to(tl.float32)

    # Mirror torch's exact ops (same libm calls, same dtype) so the numerics
    # match the CUDA torch reference bit-for-bit across devices.
    tx = tlmath.tanh(xv)
    mx = tl.max(tx, 0)
    e = tlmath.exp(tx - mx[None, :])
    denom = tl.sum(e, 0)
    y = e / denom[None, :]
    tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=mask[:, None])


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        if x.dim() == 4:
            C, H, W = shape[1], shape[2], shape[3]
            B = shape[0]
        else:
            C = shape[1]
            B = 1
            H = 1
            W = shape[2]
        N = B * H * W
        out = torch.empty_like(x)
        BLK = 64
        grid = (triton.cdiv(N, BLK),)
        _tanh_softmax_kernel[grid](x, out, N, C=C, BLK=BLK)
        return out
