import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_avgpool1d_kernel(x_ptr, out_ptr, seq_len, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # Each program handles one batch element
    # seq_len is the input sequence length (1024)
    # output length is seq_len // 2
    base = pid * seq_len
    # Load pairs of elements and compute mish then average
    # output[i] = (mish(x[2*i]) + mish(x[2*i+1])) / 2
    out_len = seq_len // 2
    for off in range(0, out_len, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < out_len
        # Load x[2*idx] and x[2*idx+1]
        x0 = tl.load(x_ptr + base + 2 * idx, mask=mask, other=0.0)
        x1 = tl.load(x_ptr + base + 2 * idx + 1, mask=mask, other=0.0)
        # Mish: x * tanh(ln(1 + exp(x)))
        # Use stable form: mish(x) = x * (1 - 2 / (exp(2x) + 1)) for x >= 0
        #                 mish(x) = x * exp(x) / (1 + exp(x)) for x < 0
        # Simpler: use tanh formulation
        # tanh(ln(1 + exp(x))) = 1 - 2 / (exp(x) + 1) for stability
        # Actually: ln(1+exp(x)) can overflow. Use softplus form.
        # mish(x) = x * tanh(softplus(x)) where softplus(x) = ln(1+exp(x))
        # stable softplus: max(x,0) + ln(1 + exp(-|x|))
        # But simpler: use the identity tanh(ln(1+e^x)) = 1 - 2/(e^x + 1)
        # For large x, e^x overflows. Use:
        #   if x > 0: tanh(ln(1+e^x)) ~= 1 (since ln(1+e^x) ~= x, tanh(x) ~= 1)
        #   Actually let's just use: mish(x) = x * (1 - 2*exp(-x)/(1+exp(-x))) for x>0
        #                            mish(x) = x * exp(x) * (1 - exp(-x)) / (1 + exp(-x)) ... complex
        # Simplest stable approach:
        # softplus(x) = log(1 + exp(x)) computed stably
        # Then tanh of that.
        # Let's use: for numerical stability
        #   exp_x = exp(x) can overflow for x > ~709
        #   Use: mish(x) = x * tanh(log(1 + exp(x)))
        #   log(1 + exp(x)) = max(x, 0) + log1p(exp(-|x|))
        #   tanh(y) = (exp(y) - exp(-y)) / (exp(y) + exp(-y)) = 1 - 2/(exp(2y) + 1)
        # For large y, tanh(y) -> 1
        # Let's just compute it directly with tl math functions
        softplus0 = tl.log(1.0 + tl.exp(x0))
        softplus1 = tl.log(1.0 + tl.exp(x1))
        mish0 = x0 * tl.tanh(softplus0)
        mish1 = x1 * tl.tanh(softplus1)
        result = (mish0 + mish1) / 2.0
        tl.store(out_ptr + pid * out_len + idx, result, mask=mask)


def _mish_avgpool1d(x):
    out = torch.empty((x.shape[0], x.shape[1] // 2), device=x.device, dtype=x.dtype)
    BLOCK = 128
    grid = (x.shape[0],)
    _mish_avgpool1d_kernel[grid](x, out, x.shape[1], BLOCK=BLOCK)
    return out


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        return _mish_avgpool1d(x)
