import torch
import torch.nn as nn
import triton
import triton.language as tl


# SELU constants (match torch.nn.functional.selu defaults)
_SCALE = tl.constexpr(1.0507009873554804934193349852946)
_ALPHA = tl.constexpr(1.6732632423543772840177495889337)


@triton.jit
def _softplus_selu_kernel(x_ptr, out_ptr, n_elements,
                          BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)

    # Softplus: log(1 + exp(x))
    sp = tl.log(1.0 + tl.exp(x))

    # SELU: scale * (max(0, x) - min(0, x) + exp(min(0, x)) - 1)
    x_max = tl.maximum(sp, 0.0)
    x_min = tl.minimum(sp, 0.0)
    selu = _SCALE * (x_max - x_min + tl.exp(x_min) - 1.0)

    tl.store(out_ptr + offs, selu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features

    def forward(self, x):
        x = x.view(-1, self.input_features)
        x = x.contiguous()
        n_elements = x.numel()
        out = torch.empty_like(x)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _softplus_selu_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
