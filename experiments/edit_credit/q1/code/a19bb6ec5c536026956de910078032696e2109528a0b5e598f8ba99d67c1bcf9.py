import torch
import torch.nn as nn
import triton
import triton.language as tl


# fused Softplus -> SELU
# Softplus(x) = log(1 + exp(x)), beta=1, threshold=20
# SELU(x) = scale * (max(x, 0) + softplus(alpha*x) - alpha), scale=1.0507009873554805, alpha=1.0507009873554804674


@triton.jit
def _softplus_selu_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)

    beta = 1.0
    threshold = 20.0
    alpha = 1.0507009873554804674
    scale = 1.0507009873554805

    # Softplus: log(1+exp(beta*x)), with threshold for stability
    bx = beta * x
    # use log1p(exp(x)) form for stability
    sp = tl.where(bx > threshold, bx, tl.log1p(tl.exp(bx)))

    # SELU: scale * max(x,0) + scale * softplus(alpha*x) - scale*alpha
    ax = alpha * sp
    selu = scale * tl.maximum(sp, 0.0) + scale * tl.log1p(tl.exp(-ax)) - scale * alpha

    tl.store(y_ptr + offs, selu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features

    def forward(self, x):
        x2 = x.view(-1, self.input_features)
        n = x2.numel()
        y = torch.empty_like(x2)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _softplus_selu_kernel[grid](x2, y, n, BLOCK_SIZE=BLOCK_SIZE)
        return y
