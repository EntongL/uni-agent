import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_mish_kernel(X, Out, S3, S1, S2, S3_stride, BLOCK: tl.constexpr):
    # x shape: (S0, 3, S2, S3); cumsum along dim 1 (length 3), then mish.
    # Each program handles one (s0, s2) row over the contiguous S3 axis.
    row = tl.program_id(0)
    s2 = row % S2
    s0 = row // S2
    base = s0 * (3 * S2 * S3_stride) + s2 * S3_stride
    offs = tl.arange(0, BLOCK)
    mask = offs < S3
    x0 = tl.load(X + base + offs, mask=mask, other=0.0).to(tl.float32)
    x1 = tl.load(X + base + S1 + offs, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(X + base + 2 * S1 + offs, mask=mask, other=0.0).to(tl.float32)
    a0 = x0
    a1 = a0 + x1
    a2 = a1 + x2
    tl.store(Out + base + offs, (a0 * tl.sigmoid(a0)).to(Out.dtype.element_ty), mask=mask)
    tl.store(Out + base + S1 + offs, (a1 * tl.sigmoid(a1)).to(Out.dtype.element_ty), mask=mask)
    tl.store(Out + base + 2 * S1 + offs, (a2 * tl.sigmoid(a2)).to(Out.dtype.element_ty), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        s0, d1, s2, s3 = x.shape
        grid = (s0 * s2,)
        _cumsum_mish_kernel[grid](
            x, out, s3, x.stride(1), s2, x.stride(2),
            BLOCK=512,
        )
        return out
