import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_eq_kernel(X_ptr, BIAS_ptr, OUT_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(X_ptr + offsets, mask=mask)
    # softplus(x) = log(1 + exp(x))
    sp = tl.log(1.0 + tl.exp(x))
    bias_val = tl.load(BIAS_ptr)
    result = (sp == bias_val)

    tl.store(OUT_ptr + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x_shape = x.shape
        x_flat = x.reshape(-1)
        n_elements = x_flat.numel()
        out = torch.empty(x_flat.shape, dtype=torch.bool, device=x.device)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _softplus_eq_kernel[grid](x_flat, self.bias, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)

        return out.reshape(x_shape)
