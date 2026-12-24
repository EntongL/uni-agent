import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_avgpool1d_kernel(x_ptr, out_ptr, seq_len, BLOCK: tl.constexpr):
    # Each program handles one batch element
    batch = tl.program_id(0)
    x = x_ptr + batch * seq_len
    # output length is seq_len // 2
    out_len = seq_len // 2
    for i in range(0, out_len, BLOCK):
        idx = i + tl.arange(0, BLOCK)
        mask = idx < out_len
        # load two elements for avg pool
        a = tl.load(x + 2 * idx, mask=mask, other=0.0)
        b = tl.load(x + 2 * idx + 1, mask=mask, other=0.0)
        # mish: x * tanh(softplus(x)) = x * tanh(ln(1 + exp(x)))
        # softplus(x) = ln(1 + exp(x))
        # tanh(y) = 2 * sigmoid(2y) - 1
        a_mish = a * tl.math.tanh(tl.math.log1p(tl.exp(a)))
        b_mish = b * tl.math.tanh(tl.math.log1p(tl.exp(b)))
        result = (a_mish + b_mish) / 2.0
        tl.store(out_ptr + batch * out_len + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        batch_size, seq_len = x.shape
        out = torch.empty((batch_size, seq_len // 2), device=x.device, dtype=x.dtype)
        BLOCK = 256
        grid = (batch_size,)
        _mish_avgpool1d_kernel[grid](x, out, seq_len, BLOCK=BLOCK)
        return out
