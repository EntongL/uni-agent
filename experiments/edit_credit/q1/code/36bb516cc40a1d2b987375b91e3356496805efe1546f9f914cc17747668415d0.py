import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kl_div_bias_kernel(x_ptr, bias_ptr, out_ptr, n_elements, n_cols,
                        BLOCK: tl.constexpr):
    # One program per output column. Each program reduces the whole input to
    # the mean KL scalar (single Triton kernel, no min(), no second launch).
    col = tl.program_id(0)
    acc = 0.0
    for start in range(0, n_elements, BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
        input_v = tl.maximum(x, 0.0)
        target_v = x
        input_safe = tl.where(input_v > 0, input_v, 1.0)
        target_safe = tl.where(target_v > 0, target_v, 1.0)
        kl = input_v * (tl.log(input_safe) - tl.log(target_safe))
        acc += tl.sum(kl, axis=0)
    mean = acc / n_elements
    bias = tl.load(bias_ptr + col)
    tl.store(out_ptr + col, mean + bias)


class ModelNew(nn.Module):
    def __init__(self, reduction_ratio, in_features, bias_shape):
        super().__init__()
        self.reduction_ratio = reduction_ratio
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        n_cols = x.shape[-1]
        n_elements = x.numel()
        BLOCK = 1024
        out = torch.empty(n_cols, dtype=x.dtype, device=x.device)
        _kl_div_bias_kernel[(n_cols,)](x, self.bias, out, n_elements, n_cols,
                                       BLOCK=BLOCK)
        return out
