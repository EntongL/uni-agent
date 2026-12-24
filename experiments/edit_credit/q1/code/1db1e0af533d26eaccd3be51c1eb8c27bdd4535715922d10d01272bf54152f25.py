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
    BO,  # B * O
    BOCO,  # B * C * O
    BLOCK_O: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_bc = tl.program_id(0)
    pid_b = pid_bc // C
    pid_c = pid_bc % C

    x_base = X + (pid_b * C + pid_c) * W
    out_base = OUT + (pid_b * C + pid_c) * O
    out_base2 = OUT + B * CO + (pid_b * C + pid_c) * O

    offs_o = tl.arange(0, BLOCK_O)
    offs_w = tl.arange(0, BLOCK_W)
    o_mask = offs_o < O

    start = (offs_o * W) // O
    end = ((offs_o + 1) * W) // O
    count = end - start

    # window element j of output o lives at input start[o] + j
    win = start[:, None] + offs_w[None, :]
    wmask = (offs_w[None, :] < count[:, None]) & o_mask[:, None]
    vals = tl.load(x_base + win, mask=wmask, other=0.0)
    avg = tl.sum(vals, 1) / count

    tl.store(out_base + offs_o, avg, mask=o_mask)
    tl.store(out_base2 + offs_o, avg, mask=o_mask)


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
        BLOCK_W = triton.next_power_of_2(count)
        BLOCK_O = triton.next_power_of_2(O)
        grid = (B * C,)
        _adaptive_avgpool1d_stack_kernel[grid](
            x, out, B, C, W, O, C * O, B * O, B * C * O,
            BLOCK_O=BLOCK_O, BLOCK_W=BLOCK_W,
        )
        return out
