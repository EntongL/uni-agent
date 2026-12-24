import torch
import torch.nn as nn
import triton
import triton.language as tl


# fused Softplus -> SELU
# Softplus(x) = log(1 + exp(x)), beta=1, threshold=20
# SELU(x) = scale * (max(x, 0) + softplus(alpha*x) - alpha)
#   scale=1.0507009873554805, alpha=1.0507009873554804674
# PyTorch's stable softplus form: for z<=0 use z*log1p(exp(-|z|)), else log(exp(z)+1).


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

    # Softplus(x) with threshold; stable small-|x| via x*log1p(exp(-|x|))
    bx = beta * x
    sp_neg = tl.log(tl.exp(bx) + 1.0)            # valid for large bx
    bx_abs = tl.abs(bx)
    sp_small = bx * tl.log(1.0 - tl.exp(-bx_abs))  # = bx*log1p(exp(-|bx|))
    sp = tl.where(bx > threshold, bx,
                  tl.where(bx <= 0.0, sp_small, sp_neg))

    # SELU: stable softplus(alpha*sp) using z*log1p(exp(-|z|)) for z<=0
    ax = alpha * sp
    sp_neg_ax = tl.log(tl.exp(ax) + 1.0)
    ax_abs = tl.abs(ax)
    sp_small_ax = ax * tl.log(1.0 - tl.exp(-ax_abs))
    sp_ax = tl.where(ax > threshold, ax,
                     tl.where(ax <= 0.0, sp_small_ax, sp_neg_ax))

    selu = scale * (tl.maximum(sp, 0.0) + sp_ax - alpha)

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
