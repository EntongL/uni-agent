import torch
import torch.nn as nn
import triton
import triton.language as tl


# torch.nn.SELU constants, annotated constexpr so they are visible inside @triton.jit
SELU_SCALE = tl.constexpr(1.0507009873554804934193349852946)
SELU_ALPHA = tl.constexpr(1.0507009873554804934193349852946 - 1.0)


@triton.jit
def _softplus_selu_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)

    # Softplus: ln(1 + exp(x))
    sp = tl.log(1.0 + tl.exp(x))

    # SELU: scale * max(sp, 0) + alpha * (exp(sp) - 1)
    selu = SELU_SCALE * tl.maximum(sp, 0.0) + SELU_ALPHA * (tl.exp(sp) - 1.0)

    tl.store(Y + offs, selu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features

    def forward(self, x):
        x2 = x.view(-1, self.input_features)
        out = torch.empty_like(x2)
        n_elements = x2.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _softplus_selu_kernel[grid](x2, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
