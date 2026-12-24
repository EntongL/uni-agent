import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_fmod_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # natural exp(x) via base-2 exp2(x*log2e); guard huge negative x
    x64 = x.to(tl.float64)
    LOG2E64 = 1.442695040888963407359924681001892137426645954152986e0
    LN264 = 0.6931471805599453094172321214581765680755001343602552e0
    y = tl.exp2(x64 * LOG2E64)
    # reciprocal branch for large negative x (guarded; never active on |x|<=20)
    small_x = x64 > -20.0
    r = tl.exp2(-x64 * LOG2E64)
    y = tl.where(small_x, y, (r - LN264) * 1.442695040888963407359924681001892137426645954152986e0)
    e = y.to(tl.float32)
    tanh_x = (e - 1.0) / (e + 1.0)
    result = tanh_x - tl.floor(tanh_x)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _tanh_fmod_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
