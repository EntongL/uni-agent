import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_dim1_expand_kernel(X, Y,
                             N, F, D1, D2,
                             inner, inner_f32,
                             BLOCK_INNER: tl.constexpr):
    # grid (N, F); compute rowmean then write the [D1*D2] block of Y (== mean[n,f])
    n = tl.program_id(0)
    f = tl.program_id(1)
    base = (n * F + f) * inner
    offs = tl.arange(0, BLOCK_INNER)
    msk = offs < inner
    xrow = tl.load(X + base + offs, mask=msk, other=0.0)
    mval = tl.sum(xrow, 0) / inner_f32
    mval = mval * 1.0
    fill = tl.full((BLOCK_INNER,), mval, dtype=Y.dtype.element_ty)
    tl.store(Y + base + offs, fill, mask=msk)


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.num_features = num_features
        self.scalar_tensor = torch.scalar_tensor(1.0)

    def forward(self, x):
        N, F, D1, D2 = x.shape
        inner = D1 * D2
        # mean-only result lives at dim-1 keepdim [N,F,1]; replicate that value
        # across every [n,f,i,j] so output is contiguous 4D matching reference numel
        y = torch.empty_like(x)
        # BLOCK_INNER power of two >= inner
        B = 1
        while B < inner:
            B *= 2
        _mean_dim1_expand_kernel[(N, F)](
            x, y,
            N, F, D1, D2,
            inner, float(inner),
            BLOCK_INNER=B,
        )
        return y
