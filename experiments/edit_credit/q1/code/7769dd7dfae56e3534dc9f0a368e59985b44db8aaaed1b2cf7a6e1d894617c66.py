import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_avgpool1d_kernel(x_ptr, out_ptr, seq_len, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # Each program handles one batch element's pair of outputs
    # output length = seq_len // 2
    out_len = seq_len // 2
    # process BLOCK output elements per program
    offs = tl.arange(0, BLOCK)
    mask = offs < out_len
    # load 2*BLOCK input elements (pairs)
    in_offs = 2 * (pid * BLOCK + offs)
    x0 = tl.load(x_ptr + in_offs, mask=mask, other=0.0)
    x1 = tl.load(x_ptr + in_offs + 1, mask=mask, other=0.0)
    # mish: x * tanh(ln(1 + exp(x)))
    # use stable form: x * x * sigmoid(x) / (1 + exp(-x)) ... actually
    # mish(x) = x * tanh(log(1 + exp(x)))
    # For numerical stability: tanh(log(1+exp(x))) = 1 - 2/(exp(2*log(1+exp(x)))+1)
    # Simpler: use the identity mish(x) = x * (1 - 2/(exp(x) + 1)) for x >= 0
    # and for x < 0: mish(x) = x * exp(x) * (1 - 2/(exp(x)+1)) / (1+exp(x))
    # Actually simplest stable: mish(x) = x * tanh(log(1+exp(x)))
    # log(1+exp(x)) = softplus(x) = max(x,0) - log1p(exp(-|x|))
    # Let's just compute directly with exp
    exp_x0 = tl.exp(x0)
    exp_x1 = tl.exp(x1)
    # tanh(log(1+exp(x))) = (exp(2*log(1+exp(x))) - 1) / (exp(2*log(1+exp(x))) + 1)
    # = ((1+exp(x))^2 - 1) / ((1+exp(x))^2 + 1)
    # = (exp(x)^2 + 2*exp(x)) / (exp(x)^2 + 2*exp(x) + 2)
    # Simpler: just use tl.math.tanh(tl.log(1 + exp(x)))
    # But for large x, exp(x) overflows. Use softplus form.
    # softplus(x) = log(1 + exp(x))
    # For x > 20: softplus(x) ≈ x
    # For x <= 20: softplus(x) = log(1 + exp(x))
    sp0 = tl.where(x0 > 20, x0, tl.log(1 + exp_x0))
    sp1 = tl.where(x1 > 20, x1, tl.log(1 + exp_x1))
    mish0 = x0 * tl.math.tanh(sp0)
    mish1 = x1 * tl.math.tanh(sp1)
    result = (mish0 + mish1) / 2.0
    tl.store(out_ptr + pid * BLOCK + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        seq_len = x.shape[1]
        out = torch.empty((batch_size, seq_len // 2), device=x.device, dtype=x.dtype)
        BLOCK = 128
        grid = (batch_size,)
        _mish_avgpool1d_kernel[grid](x, out, seq_len, BLOCK=BLOCK)
        return out
