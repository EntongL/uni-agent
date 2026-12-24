import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_selu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)

    # Softplus: log(1 + exp(x)), beta=1, threshold=20.  Use fp32-precision libm
    # (expf/logf) rather than the low-precision device approximations so the
    # transcendental math is evaluated at single-precision accuracy.
    xp = tl.where(x > 20.0, x, tl.math.logf(1.0 + tl.math.expf(x)))

    # SELU: scale * max(0, xp) + alpha * (exp(max(0, xp)) - 1)
    selu_scale = 1.0507009873554805
    selu_alpha = 1.0507009873554805
    xp_pos = tl.maximum(xp, 0.0)
    y = selu_scale * xp_pos + selu_alpha * (tl.math.expf(xp_pos) - 1.0)

    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features

    def forward(self, x):
        x2d = x.reshape(-1, self.input_features)
        out = torch.empty_like(x2d)
        n_elements = x2d.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _softplus_selu_kernel[grid](x2d, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(-1, self.input_features)
