import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_selu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)

    # Softplus: log(1 + exp(x))
    exp_x = tl.exp(x)
    sp = tl.log(1.0 + exp_x)

    # SELU: scale * max(alpha * exp(y - 1), y)
    scale = 1.0507009873554805
    alpha = 1.6732632423543772
    exp_term = alpha * tl.exp(sp - 1.0)
    selu = scale * tl.maximum(exp_term, sp)

    tl.store(out_ptr + offsets, selu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        out = torch.empty_like(x)

        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _softplus_selu_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)

        return out.view(-1, self.input_features)
