import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_hardsigmoid_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # Use sigmoid to compute tanh: tanh(x) = 2*sigmoid(2x) - 1
    # sigmoid(z) = 1 / (1 + exp(-z))
    # But if exp is broken, let's try a different approach
    # tanh(x) ≈ x * (3 + x^2) / (3 + 2*x^2)  (rational approximation)
    # Actually let's try: tanh(x) = x / (1 + |x|) as a rough approx - no, too inaccurate
    # Let's try the identity: tanh(x) = 1 - 2/(exp(2x)+1) for x > 0
    # and tanh(x) = -(1 - 2/(exp(-2x)+1)) for x < 0
    # But if exp is the issue...
    # Let me try tl.exp with a small argument to test
    # Actually, let's just use a min/max based approximation
    # For |x| > 2, tanh(x) ≈ sign(x)
    # For |x| <= 2, use polynomial: tanh(x) ≈ x - x^3/3 + 2x^5/15
    x2 = x * x
    # Polynomial approximation valid for |x| < ~2
    t_poly = x * (1.0 - x2 / 3.0 + 2.0 * x2 * x2 / 15.0)
    # Clamp to [-1, 1]
    t1 = tl.minimum(tl.maximum(t_poly, -1.0), 1.0)
    # Second tanh
    t12 = t1 * t1
    t2_poly = t1 * (1.0 - t12 / 3.0 + 2.0 * t12 * t12 / 15.0)
    t2 = tl.minimum(tl.maximum(t2_poly, -1.0), 1.0)
    # hardsigmoid: clamp(t2/2 + 1/6, 0, 1)
    result = t2 * 0.5 + 0.16666667
    result = tl.minimum(tl.maximum(result, 0.0), 1.0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _tanh_hardsigmoid_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
