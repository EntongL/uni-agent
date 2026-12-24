import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_avgpool1d_kernel(x_ptr, out_ptr, seq_len, BLOCK: tl.constexpr):
    # x is (batch, seq_len), out is (batch, seq_len//2)
    row = tl.program_id(0)
    out_len = seq_len // 2
    for tile_start in range(0, out_len, BLOCK):
        offs = tile_start + tl.arange(0, BLOCK)
        mask = offs < out_len
        in_idx = 2 * offs
        x0 = tl.load(x_ptr + row * seq_len + in_idx, mask=mask, other=0.0)
        x1 = tl.load(x_ptr + row * seq_len + in_idx + 1, mask=mask, other=0.0)
        # mish(x) = x * tanh(log(1 + exp(x)))
        # Use: tanh(log(1+exp(x))) = 1 - 2/(exp(log(1+exp(x))) + 1) ... no
        # Simpler: mish(x) = x * (exp(x) - exp(-x)) / (exp(x) + exp(-x) + 2) * ... no
        # Just use: sigma = 1/(1+exp(-x)), then mish = x * (2*sigma - 1) * ... no
        # Actually: tanh(log(1+exp(x))) = tanh(softplus(x))
        # Let's use: for the whole range, compute exp carefully
        # mish(x) = x * tanh(log(1 + exp(x)))
        # = x * (exp(2*log(1+exp(x))) - 1) / (exp(2*log(1+exp(x))) + 1)
        # Let u = exp(x). Then log(1+u), and tanh of that.
        # tanh(a) = (exp(a)-exp(-a))/(exp(a)+exp(-a))
        # a = log(1+u), exp(a) = 1+u, exp(-a) = 1/(1+u)
        # tanh(a) = ((1+u) - 1/(1+u)) / ((1+u) + 1/(1+u))
        # = ((1+u)^2 - 1) / ((1+u)^2 + 1)
        # = (u^2 + 2u) / (u^2 + 2u + 2)
        # = u*(u+2) / (u*(u+2) + 2)
        # For large x, u overflows. Use alternative:
        # For x > 0: tanh(log(1+exp(x))) = 1 - 2*exp(-x)/(1+exp(x))^2 ... complex
        # Simpler stable approach:
        # softplus(x) = max(x,0) + log1p(exp(-|x|))
        # Then tanh(softplus(x))
        sp0 = tl.maximum(x0, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(x0)))
        sp1 = tl.maximum(x1, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(x1)))
        # tanh(sp) = (exp(2*sp) - 1) / (exp(2*sp) + 1)
        # For sp >= 0 (always true since softplus >= 0):
        # tanh(sp) = 1 - 2/(exp(2*sp) + 1)
        # For large sp, exp(2*sp) overflows, but tanh -> 1
        # Use: tanh(sp) = 1 - 2*exp(-2*sp)/(1 + exp(-2*sp)) for sp > 0
        # Or just: since sp >= 0, tanh(sp) = 1 - 2/(exp(2*sp)+1)
        # For sp > 20, tanh(sp) ≈ 1.0
        t0 = tl.where(sp0 > 20.0, 1.0, tl.math.tanh(sp0))
        t1 = tl.where(sp1 > 20.0, 1.0, tl.math.tanh(sp1))
        mish0 = x0 * t0
        mish1 = x1 * t1
        result = (mish0 + mish1) / 2.0
        tl.store(out_ptr + row * out_len + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        seq_len = x.shape[1]
        out = torch.empty((batch_size, seq_len // 2), device=x.device, dtype=x.dtype)
        BLOCK = 256
        grid = (batch_size,)
        _mish_avgpool1d_kernel[grid](x, out, seq_len, BLOCK=BLOCK)
        return out
