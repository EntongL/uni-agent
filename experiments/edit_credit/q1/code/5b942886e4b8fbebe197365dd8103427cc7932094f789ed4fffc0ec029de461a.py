import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_prod_kernel(x_ptr, out_ptr, height, width, block_size: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * height * width
    offs = tl.arange(0, block_size)
    mask = offs < (height * width)
    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
    # mish: x * tanh(softplus(x))
    softplus = tl.log(1.0 + tl.exp(x))
    mish = x * tl.math.tanh(softplus)
    # product via log-sum to avoid underflow/overflow
    log_abs = tl.log(tl.abs(mish) + 1e-30)
    log_sum = tl.sum(log_abs, axis=0)
    neg_count = tl.sum(tl.where(mish < 0, 1.0, 0.0), axis=0)
    sign_result = tl.where(neg_count % 2 == 0, 1.0, -1.0)
    result = sign_result * tl.exp(log_sum)
    tl.store(out_ptr + pid, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch, channel, height, width = x.shape
        out = torch.empty((batch, channel), device=x.device, dtype=x.dtype)
        block_size = 4096
        grid = (batch * channel,)
        _mish_prod_kernel[grid](x, out, height, width, block_size=block_size)
        return out
