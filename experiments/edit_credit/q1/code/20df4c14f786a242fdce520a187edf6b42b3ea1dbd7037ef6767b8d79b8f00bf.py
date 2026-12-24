import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_avgpool1d_kernel(x_ptr, out_ptr, total_out, seq_len, BLOCK: tl.constexpr):
    # Flat 1D grid over all output elements
    # total_out = batch * (seq_len // 2)
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total_out
    # Convert flat index to (row, col)
    row = offs // (seq_len // 2)
    col = offs % (seq_len // 2)
    in_idx = row * seq_len + 2 * col
    x0 = tl.load(x_ptr + in_idx, mask=mask, other=0.0)
    x1 = tl.load(x_ptr + in_idx + 1, mask=mask, other=0.0)
    # mish(x) = x * tanh(softplus(x))
    sp0 = tl.maximum(x0, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(x0)))
    sp1 = tl.maximum(x1, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(x1)))
    t0 = tl.where(sp0 > 20.0, 1.0, tl.math.tanh(sp0))
    t1 = tl.where(sp1 > 20.0, 1.0, tl.math.tanh(sp1))
    mish0 = x0 * t0
    mish1 = x1 * t1
    result = (mish0 + mish1) / 2.0
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        seq_len = x.shape[1]
        out_len = seq_len // 2
        total_out = batch_size * out_len
        out = torch.empty((batch_size, out_len), device=x.device, dtype=x.dtype)
        BLOCK = 256
        grid = (triton.cdiv(total_out, BLOCK),)
        _mish_avgpool1d_kernel[grid](x, out, total_out, seq_len, BLOCK=BLOCK)
        return out
