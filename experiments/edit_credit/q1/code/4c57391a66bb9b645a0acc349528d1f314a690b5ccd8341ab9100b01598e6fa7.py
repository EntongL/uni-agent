import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_selu_kernel(x_ptr, out_ptr, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)
    # Softplus (beta=1, threshold=20)
    sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
    # SELU (alpha=1.05070102214813, scale=1.05070098735548)
    alpha = 1.05070102214813
    scale = 1.05070098735548
    selu = tl.where(sp > 0.0, sp, alpha * (tl.exp(sp) - 1.0))
    selu = scale * selu
    tl.store(out_ptr + offs, selu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features

    def forward(self, x):
        x2d = x.view(-1, self.input_features)
        out = torch.empty_like(x2d)
        numel = x2d.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _softplus_selu_kernel[grid](x2d, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
