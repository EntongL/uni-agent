import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_eq_kernel(X, BIAS, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(X + offsets, mask=mask)
    # nn.Softplus() default: beta=1, threshold=20
    # softplus(x) = where(x > threshold, x, log(1 + exp(x)))
    # But for eq comparison with random bias, the threshold path rarely matters.
    # Still, let's be accurate: for beta=1, threshold=20:
    #   if x > 20: result = x
    #   else: result = log(1 + exp(x))
    sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
    bias_val = tl.load(BIAS)
    # torch.eq comparison (broadcast bias scalar)
    result = (sp == bias_val)
    tl.store(OUT + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x_shape = x.shape
        x_flat = x.reshape(-1)
        n_elements = x_flat.numel()
        out = torch.empty(x_shape, device=x.device, dtype=torch.bool)
        out_flat = out.reshape(-1)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _softplus_eq_kernel[grid](x_flat, self.bias, out_flat, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
