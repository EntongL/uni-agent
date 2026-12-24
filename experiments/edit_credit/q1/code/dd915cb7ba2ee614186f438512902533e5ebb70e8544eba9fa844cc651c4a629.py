import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avg_pool1d_softplus_kernel(x, out,
                                batch, channels, out_len,
                                BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    block_start = tl.program_id(1) * BLOCK_SIZE
    # row indexes over batch * channels
    base = x + row * (out_len * 2)
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < out_len
    x0 = tl.load(base + offs * 2, mask=mask)
    x1 = tl.load(base + offs * 2 + 1, mask=mask)
    avg = (x0 + x1) * 0.5
    # softplus: log(1 + exp(avg)), numerically stable
    ap = tl.maximum(avg, 0)
    sp = ap + tl.log1p(tl.exp(-tl.abs(avg)))
    out_base = out + row * out_len
    tl.store(out_base + offs, sp, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        batch, channels, length = x.shape
        out_len = length // 2
        out = torch.empty((batch, channels, out_len), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 128
        grid = (batch * channels, triton.cdiv(out_len, BLOCK_SIZE))
        _avg_pool1d_softplus_kernel[grid](x, out, batch, channels, out_len,
                                          BLOCK_SIZE=BLOCK_SIZE)
        return out
