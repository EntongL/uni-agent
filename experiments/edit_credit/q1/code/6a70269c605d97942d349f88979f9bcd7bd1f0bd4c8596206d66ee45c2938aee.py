import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_bitwise_xor_kernel(x_ptr, bias_ptr, out_ptr, n_elements, num_features, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.maximum(x, 0.0)
    x_int = x.to(tl.int32)
    bias_idx = offs % num_features
    bias_val = tl.load(bias_ptr + bias_idx, mask=mask)
    result = x_int ^ bias_val
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.bias = nn.Parameter(torch.randn(num_features))
        self.num_features = num_features

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _relu_bitwise_xor_kernel[grid](
            x, self.bias, out, n_elements, self.num_features,
            BLOCK=BLOCK,
        )
        return out
