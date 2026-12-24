import torch
import torch.nn as nn
import triton
import triton.language as tl


# Softplus (PyTorch nn.Softplus default): beta=1.0, threshold=20.0
# SELU (PyTorch nn.SELU default): scale, alpha constants below.

_SPU_SCALE = 1.0507009873554804934193349852946
_SPU_ALPHA = 1.6732632423543772840177697317085


@triton.jit
def _softplus_selu_kernel(x_ptr, out_ptr, total, scale, alpha,
                          BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(x_ptr + offs, mask=mask)

    # Softplus: beta=1, threshold=20
    #   x*beta > threshold  -> x
    #   x > 0               -> log(1 + exp(x))
    #   else                -> exp(x)
    pos = x > 0.0
    big = x > 20.0
    sp_pos = tl.log(1.0 + tl.exp(x))
    sp_neg = tl.exp(x)
    sp = tl.where(big, x, tl.where(pos, sp_pos, sp_neg))

    # SELU: scale*max(sp,0) + min(sp,0)
    #   sp >= 0 -> scale * sp
    #   sp < 0  -> scale * (exp(sp) - 1)
    selu_pos = scale * sp
    selu_neg = scale * (tl.exp(sp) - 1.0)
    y = tl.where(sp >= 0.0, selu_pos, selu_neg)

    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features

    def forward(self, x):
        x = x.view(-1, self.input_features)
        out = torch.empty_like(x)
        total = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _softplus_selu_kernel[grid](x, out, total, _SPU_SCALE, _SPU_ALPHA,
                                    BLOCK_SIZE=BLOCK_SIZE)
        return out
