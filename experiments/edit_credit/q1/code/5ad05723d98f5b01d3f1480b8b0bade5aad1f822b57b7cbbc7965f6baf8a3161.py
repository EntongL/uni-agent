import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avg_pool1d_stack_kernel(
    x_ptr,
    out_ptr,
    B, C, W, O,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    o = pid % O
    c = (pid // O) % C
    b = pid // (O * C)

    # input row for (b, c)
    in_row = x_ptr + (b * C + c) * W
    # output rows for the two stacked copies: out shape [2, B, C, O]
    # copy 0: out[0, b, c, o] ; copy 1: out[1, b, c, o]
    base = (b * C + c) * O + o
    out_row0 = out_ptr + base
    out_row1 = out_ptr + (B * C * O) + base

    # adaptive avg pool1d: output o covers input indices [o*W//O, (o+1)*W//O)
    start = (o * W) // O
    end = ((o + 1) * W) // O
    count = end - start

    offs = tl.arange(0, BLOCK_W)
    mask = offs < count
    vals = tl.load(in_row + start + offs, mask=mask, other=0.0)
    avg = tl.sum(vals, axis=0) / count

    tl.store(out_row0, avg)
    tl.store(out_row1, avg)


class ModelNew(nn.Module):
    def __init__(self, in_channels, output_size):
        super().__init__()
        self.in_channels = in_channels
        self.output_size = output_size

    def forward(self, x):
        B, C, W = x.shape
        O = self.output_size
        out = torch.empty((2, B, C, O), device=x.device, dtype=x.dtype)
        grid = (B * C * O,)
        _adaptive_avg_pool1d_stack_kernel[grid](
            x, out, B, C, W, O, BLOCK_W=1024
        )
        return out
