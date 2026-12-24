import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _ln_min_fused(
    x_ptr, w_ptr, b_ptr, scale_ptr, M, N, eps, HAS_AFFINE,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    sv = tl.load(scale_ptr)
    if HAS_AFFINE:
        w = tl.load(w_ptr + cols, mask=mask, other=0.0)
        b = tl.load(b_ptr + cols, mask=mask, other=0.0)
    else:
        w = tl.zeros((BLOCK_N,), dtype=x_ptr.dtype.element_ty)
        b = tl.zeros((BLOCK_N,), dtype=x_ptr.dtype.element_ty)
    for r in range(pid, M, tl.num_programs(0)):
        base = r * N + cols
        x = tl.load(x_ptr + base, mask=mask, other=0.0)
        x = tl.minimum(x, sv)
        mean = tl.sum(x, axis=0) / N
        xdev = tl.where(mask, x - mean, 0.0)
        var = tl.sum(xdev * xdev, axis=0) / N
        rstd = 1.0 / tl.sqrt(var + eps)
        xhat = xdev * rstd
        y = xhat * w + b if HAS_AFFINE else xhat
        tl.store(x_ptr + base, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, elementwise_affine):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        self.scale = nn.Parameter(torch.tensor([2.0]))
        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))
        else:
            self.register_buffer('weight', torch.empty(0))
            self.register_buffer('bias', torch.empty(0))

    def forward(self, x):
        orig_shape = x.shape
        N = self.num_features
        affine = self.elementwise_affine
        if affine:
            w = self.weight.data
            b = self.bias.data
        else:
            w = x
            b = x
        sc = self.scale.data
        block_n = triton.next_power_of_2(N)

        y2d = x.reshape(-1, N).contiguous().clone()
        M = y2d.shape[0]
        _ln_min_fused[(1,)](
            y2d, w, b, sc, M, N, self.eps, affine,
            BLOCK_N=block_n,
        )
        return y2d.reshape(orig_shape)
