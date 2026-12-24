import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_div_relu_kernel(
    x_ptr,
    bias_ptr,
    out_ptr,
    N,
    stride_row,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    r = tl.maximum(x, 0.0)
    # F.kl_div(input, target, reduction='none') = target * (log(target) - input) + 1 - target
    term = r * (tl.log(r) - x) + 1.0 - r
    acc = tl.sum(tl.where(mask, term, 0.0), axis=0)
    mean = acc / N.to(tl.float32)
    bias = tl.load(bias_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + offs, mean + bias, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, reduction_ratio, in_features, bias_shape):
        super().__init__()
        self.reduction_ratio = reduction_ratio
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        N = x.numel()
        out = torch.empty_like(x)
        BLOCK = 1024
        grid = (triton.cdiv(N, BLOCK),)
        _kl_div_relu_kernel[grid](
            x,
            self.bias,
            out,
            N,
            x.stride(0) if x.dim() > 1 else 1,
            BLOCK=BLOCK,
        )
        return out
