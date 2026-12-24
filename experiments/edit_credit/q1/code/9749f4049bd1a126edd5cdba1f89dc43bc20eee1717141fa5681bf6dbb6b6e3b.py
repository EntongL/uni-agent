import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avgpool1d_stack_kernel(
    X,
    OUT,
    B, C, W, O,
    CO,  # C * O
    BLOCK_W: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_o = tl.program_id(2)

    # adaptive avg pool1d output index o -> input range [o*W//O, (o+1)*W//O)
    start = (pid_o * W) // O
    end = ((pid_o + 1) * W) // O
    count = end - start

    offs = tl.arange(0, BLOCK_W)
    mask = offs < count
    vals = tl.load(X + (pid_b * C + pid_c) * W + start + offs, mask=mask, other=0.0)
    avg = tl.sum(vals, 0) / count

    # out shape (2, B, C, O); stack two identical copies along dim 0
    base = (pid_b * C + pid_c) * O + pid_o
    tl.store(OUT + base, avg)
    tl.store(OUT + B * CO + base, avg)


class ModelNew(nn.Module):
    def __init__(self, in_channels, output_size):
        super().__init__()
        self.in_channels = in_channels
        self.output_size = output_size

    def forward(self, x):
        B, C, W = x.shape
        O = self.output_size
        x = x.contiguous()
        out = torch.empty((2, B, C, O), device=x.device, dtype=x.dtype)

        count = (W + O - 1) // O
        BLOCK_W = triton.next_power_of_2(max(1, count))
        grid = (B, C, O)
        _adaptive_avgpool1d_stack_kernel[grid](x, out, B, C, W, O, C * O, BLOCK_W=BLOCK_W)
        return out
