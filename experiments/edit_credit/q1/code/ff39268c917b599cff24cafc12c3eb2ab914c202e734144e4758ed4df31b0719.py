import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_div_mean_kernel(
    x_ptr,
    scalar_ptr,
    N,
    BLOCK: tl.constexpr,
):
    # Each program accumulates a partial sum over a tile of x into scalar_ptr
    # via atomic add. F.kl_div(input, target) elementwise = target*(log(target)-input);
    # reduction 'mean' divides the total by numel. 0*log(0) is NaN, so mask target==0.
    acc = 0.0
    start = tl.program_id(0) * BLOCK
    for off in range(start, N, BLOCK):
        offs = off + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        r = tl.maximum(x, 0.0)
        term = tl.where(r > 0.0, r * (tl.log(r) - x), 0.0)
        acc += tl.sum(tl.where(mask, term, 0.0), axis=0)
    tl.atomic_add(scalar_ptr, acc)


class ModelNew(nn.Module):
    def __init__(self, reduction_ratio, in_features, bias_shape):
        super().__init__()
        self.reduction_ratio = reduction_ratio
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        N = x.numel()
        acc = torch.zeros((), device=x.device, dtype=torch.float32)
        BLOCK = 1024
        grid = (triton.cdiv(N, BLOCK),)
        _kl_div_mean_kernel[grid](x, acc, N, BLOCK=BLOCK)
        mean = acc / float(N)
        # Reference: F.kl_div(..., reduction='mean') is a 0-d scalar; adding the
        # bias (shape (in_features,)) broadcasts to a 1-d tensor of that shape.
        out = self.bias.to(torch.float32) + mean
        return out.to(x.dtype)
