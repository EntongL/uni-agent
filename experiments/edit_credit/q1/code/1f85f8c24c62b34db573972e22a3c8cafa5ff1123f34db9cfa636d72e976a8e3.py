import torch
import torch.nn as nn
import triton
import triton.language as tl


# fused Softplus -> SELU
# Softplus(x) = log(1 + exp(x)), beta=1, threshold=20
# SELU(x) = scale * (max(x, 0) + softplus(alpha*x) - alpha)
#   scale=1.0507009873554805, alpha=1.0507009873554804674
# Stable softplus branch (z<=0 uses z*log1p(exp(-|z|)) == z*log(1-exp(-|z|))).


@triton.jit
def _softplus_selu_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)

    alpha = 1.0507009873554804674
    scale = 1.0507009873554805

    # Softplus on x rounded to fp16 (fp16-eval semantics); rest stays bf16->fp32 exact.
    bx = (x.to(tl.float16)).to(tl.float32)
    bx_abs = tl.abs(bx)
    sp_small = bx * tl.log(1.0 - tl.exp(-bx_abs))   # valid bx<=0
    sp_neg = tl.log(tl.exp(bx) + 1.0)               # valid bx>0
    sp = tl.where(bx > 20.0, bx, tl.where(bx <= 0.0, sp_small, sp_neg))

    # SELU: stable softplus(alpha*sp); alpha*sp <= 20 for all bf16 inputs (no overflow)
    ax = alpha * sp
    ax_abs = tl.abs(ax)
    sa_small = ax * tl.log(1.0 - tl.exp(-ax_abs))
    sa_neg = tl.log(tl.exp(ax) + 1.0)
    sa = tl.where(ax > 20.0, ax, tl.where(ax <= 0.0, sa_small, sa_neg))

    selu = scale * (tl.maximum(sp, 0.0) + sa - alpha)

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


if __name__ == "__main__":
    pass
