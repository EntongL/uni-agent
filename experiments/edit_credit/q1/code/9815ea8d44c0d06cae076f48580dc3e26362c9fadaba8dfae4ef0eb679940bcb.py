import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_avgpool1d_kernel(x_ptr, out_ptr, seq_len, BLOCK: tl.constexpr):
    # x is (batch, seq_len), out is (batch, seq_len//2)
    # 2D grid: (batch, tiles_per_row)
    row = tl.program_id(0)
    tile = tl.program_id(1)
    out_len = seq_len // 2
    offs = tile * BLOCK + tl.arange(0, BLOCK)
    mask = offs < out_len
    in_idx = 2 * offs
    x0 = tl.load(x_ptr + row * seq_len + in_idx, mask=mask, other=0.0)
    x1 = tl.load(x_ptr + row * seq_len + in_idx + 1, mask=mask, other=0.0)
    # mish(x) = x * tanh(softplus(x))
    sp0 = tl.maximum(x0, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(x0)))
    sp1 = tl.maximum(x1, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(x1)))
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
        BLOCK = 512
        out_len = seq_len // 2
        tiles_per_row = (out_len + BLOCK - 1) // BLOCK
        grid = (batch_size, tiles_per_row)
        _mish_avgpool1d_kernel[grid](x, out, seq_len, BLOCK=BLOCK)
        return out
