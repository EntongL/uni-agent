import torch
import triton
import triton.language as tl


@triton.jit
def _abs_log_relu_bias_kernel(x_ptr, bias_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.abs(x)
    x = tl.log(x + 1e-6)
    x = tl.maximum(x, 0.0)
    bias = tl.load(bias_ptr + tl.arange(0, 1))
    out = x + bias
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _abs_log_relu_bias_kernel[grid](x, self.bias, out, n_elements, BLOCK=BLOCK)
        return out
