import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_div_relu_bias_kernel(x_ptr, bias_ptr, out_ptr,
                             n_elements, n_rows,
                             BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    start = pid * BLOCK
    offsets = start + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    target = tl.maximum(x, 0.0)
    # KL(input, target) elementwise = input * (log(input) - log(target))
    input_safe = tl.where(x > 0, x, 1.0)
    target_safe = tl.where(target > 0, target, 1.0)
    kl = x * (tl.log(input_safe) - tl.log(target_safe))
    # mean reduction over all elements
    kl_mean = tl.sum(kl, axis=0) / n_elements
    col = offsets % n_rows
    bias = tl.load(bias_ptr + col, mask=mask, other=0.0)
    out = kl_mean + bias
    tl.store(out_ptr + offsets, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, reduction_ratio, in_features, bias_shape):
        super().__init__()
        self.reduction_ratio = reduction_ratio
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        n_rows, n_cols = x.shape
        n_elements = x.numel()
        out = torch.empty_like(x)
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _kl_div_relu_bias_kernel[grid](
            x, self.bias, out,
            n_elements, n_cols,
            BLOCK=BLOCK,
        )
        return out
