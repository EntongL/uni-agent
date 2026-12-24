import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_avgpool1d_kernel(x_ptr, out_ptr, seq_len, BLOCK: tl.constexpr):
    # x shape: (batch, seq_len), out shape: (batch, seq_len // 2)
    batch = tl.num_programs(0)
    pid = tl.program_id(0)
    # Each program handles one batch element
    # seq_len = 1024, output seq_len = 512
    # Load pairs and compute mish then average
    # mish(x) = x * tanh(ln(1 + exp(x)))
    # For each output element i: avg of mish(x[2i]) and mish(x[2i+1])
    out_len = seq_len // 2
    for off in range(0, out_len, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < out_len
        # Load x[2*idx] and x[2*idx+1]
        x0 = tl.load(x_ptr + pid * seq_len + 2 * idx, mask=mask, other=0.0)
        x1 = tl.load(x_ptr + pid * seq_len + 2 * idx + 1, mask=mask, other=0.0)
        # mish activation
        mish0 = x0 * tl.math.tanh(tl.math.log1p(tl.math.exp(x0)))
        mish1 = x1 * tl.math.tanh(tl.math.log1p(tl.math.exp(x1)))
        result = (mish0 + mish1) * 0.5
        tl.store(out_ptr + pid * out_len + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        batch, seq_len = x.shape
        out = torch.empty((batch, seq_len // 2), device=x.device, dtype=x.dtype)
        _mish_avgpool1d_kernel[(batch,)](x, out, seq_len, BLOCK=128)
        return out
