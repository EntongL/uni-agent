import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ln_kernel(
    X,
    OUT,
    stride_row,
    N,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    base = row * stride_row

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    ptr = base + offs
    x = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
    x = x * x

    mean = tl.sum(x, axis=0) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    y = xc * rstd
    tl.store(OUT + ptr, y.to(OUT.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, layer_norm_eps):
        super().__init__()
        self.in_features = in_features
        self.eps = layer_norm_eps

    def forward(self, x):
        out = torch.empty_like(x)
        N = self.in_features
        BLOCK_SIZE = triton.next_power_of_2(N)
        grid = (x.shape[0],)
        _ln_kernel[grid](
            x,
            out,
            x.stride(0),
            N,
            self.eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
