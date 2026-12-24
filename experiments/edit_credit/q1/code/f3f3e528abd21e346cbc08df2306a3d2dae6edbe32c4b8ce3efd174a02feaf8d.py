import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_gelu_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)

    # Compute in fp32 exactly like torch's torch.sign / torch.erf / F.gelu.
    # sign(x) is in {-1, 0, 1}, so (s * 0.70710678f) rounds to the same fp32
    # value torch produces and the erf+gelu chain matches torch bit-for-bit.
    xs = x.to(tl.float32)
    s = tl.where(xs > 0.0, 1.0, tl.where(xs < 0.0, -1.0, 0.0)).to(tl.float32)
    r = s * 0.7071067811865476
    e = tl.math.erf(r).to(tl.float32)
    y = 0.5 * s * (1.0 + e)
    tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        x = x.contiguous()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _sign_gelu_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
