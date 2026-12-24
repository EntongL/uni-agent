import torch
import torch.nn as nn
import triton
import triton.language as tl


# SELU constants, annotated constexpr so they are visible inside @triton.jit
SELU_SCALE: tl.constexpr = tl.constexpr(1.0507009873554804934193349852946)
SELU_ALPHA: tl.constexpr = tl.constexpr(1.0507009873554804934193349852946 - 1.0)  # ~0.0507


@triton.jit
def _softplus_selu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)

    # Softplus (default beta=1, threshold=20):
    # x >= threshold ? x : log1p(exp(x))
    # stable log1p(exp(x)) = x + log(exp(-x)+1) for x <= 0, else log(exp(x))
    large = x >= 20.0
    neg = x <= 0.0
    log1pexp = tl.where(neg, x + tl.log(tl.exp(-x) + 1.0), tl.log(tl.exp(x)))
    x_soft = tl.where(large, x, log1pexp)

    # SELU: scale * (alpha * exp(x) + 1) - alpha for x < 0 else scale * x
    negative = x_soft < 0.0
    x_selu = tl.where(negative, SELU_SCALE * (SELU_ALPHA * tl.exp(x_soft) + 1.0) - SELU_ALPHA, SELU_SCALE * x_soft)

    tl.store(out_ptr + offs, x_selu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features

    def forward(self, x):
        orig_shape = x.shape
        x2d = x.view(-1, self.input_features)
        n_elements = x2d.numel()
        out = torch.empty_like(x2d)
        BLOCK_SIZE = 1024
        grid0 = (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
        _softplus_selu_kernel[grid0](x2d, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(orig_shape)
