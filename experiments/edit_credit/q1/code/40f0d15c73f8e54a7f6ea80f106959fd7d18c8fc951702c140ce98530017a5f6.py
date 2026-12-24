import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avg_pool1d_softplus_kernel(x, out,
                                batch_size, channels, out_len,
                                BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    # row encodes batch * channels + channel
    # each program handles one (batch, channel) row and tiles over out_len
    base = x + row * (2 * out_len)  # input row length is 2*out_len
    out_base = out + row * out_len
    for start in range(0, out_len, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < out_len
        x0 = tl.load(base + 2 * offs, mask=mask)
        x1 = tl.load(base + 2 * offs + 1, mask=mask)
        avg = (x0 + x1) * 0.5
        # softplus: log(1 + exp(avg)), numerically stable
        sp = tl.maximum(avg, 0) + tl.log1p(tl.exp(-tl.abs(avg)))
        tl.store(out_base + offs, sp, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        batch_size, channels, length = x.shape
        out_len = length // 2
        out = torch.empty((batch_size, channels, out_len), device=x.device, dtype=x.dtype)
        _avg_pool1d_softplus_kernel[(batch_size * channels,)](
            x, out, batch_size, channels, out_len, BLOCK_SIZE=1024
        )
        return out
