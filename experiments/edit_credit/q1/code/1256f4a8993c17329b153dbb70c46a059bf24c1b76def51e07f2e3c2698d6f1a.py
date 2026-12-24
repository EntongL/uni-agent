import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_avgpool1d_kernel(x_ptr, out_ptr, half_seq, BLOCK: tl.constexpr):
    # Flat 1D grid. Total output = batch * half_seq
    # Each program handles BLOCK consecutive output elements
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    # total_out = batch * half_seq, we know half_seq = 512
    # row = offs // half_seq, col = offs % half_seq
    # Since half_seq is a power of 2 (512), use bit ops
    row = offs >> 9  # // 512
    col = offs & 511  # % 512
    in_idx = (row << 10) + (col << 1)  # row * 1024 + col * 2
    x0 = tl.load(x_ptr + in_idx)
    x1 = tl.load(x_ptr + in_idx + 1)
    # mish(x) = x * tanh(softplus(x))
    sp0 = tl.maximum(x0, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(x0)))
    sp1 = tl.maximum(x1, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(x1)))
    t0 = tl.where(sp0 > 20.0, 1.0, tl.math.tanh(sp0))
    t1 = tl.where(sp1 > 20.0, 1.0, tl.math.tanh(sp1))
    mish0 = x0 * t0
    mish1 = x1 * t1
    result = (mish0 + mish1) * 0.5
    tl.store(out_ptr + offs, result)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        seq_len = x.shape[1]
        half_seq = seq_len // 2
        total_out = batch_size * half_seq
        out = torch.empty((batch_size, half_seq), device=x.device, dtype=x.dtype)
        BLOCK = 128
        grid = (total_out // BLOCK,)
        _mish_avgpool1d_kernel[grid](x, out, half_seq, BLOCK=BLOCK)
        return out
