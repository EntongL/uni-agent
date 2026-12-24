import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_glu_kernel(x_ptr, out_ptr, in_channels, spatial, total_bc, BLOCK_S: tl.constexpr):
    # Grid: 256 programs
    # Each program handles a subset of (b,c) pairs
    # total_bc = batch * in_channels
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)

    # Each program handles (total_bc / num_programs) bc pairs
    bc_per_prog = total_bc // num_programs
    # Loop over bc pairs assigned to this program
    for i in range(pid * bc_per_prog, (pid + 1) * bc_per_prog):
        b = i // in_channels
        c = i % in_channels

        first_base = (b * 2 * in_channels + c) * spatial
        second_base = (b * 2 * in_channels + c + in_channels) * spatial
        out_base = i * spatial

        # Process spatial dimension in one block (spatial=1024)
        s_idx = tl.arange(0, BLOCK_S)
        mask = s_idx < spatial

        a = tl.load(x_ptr + first_base + s_idx, mask=mask, other=0.0)
        b_val = tl.load(x_ptr + second_base + s_idx, mask=mask, other=0.0)

        a = tl.log(1.0 + a)
        b_val = tl.log(1.0 + b_val)

        result = a * tl.sigmoid(b_val)
        tl.store(out_ptr + out_base + s_idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.in_channels = in_channels

    def forward(self, x):
        x = x.contiguous()
        batch, channels, height, width = x.shape
        spatial = height * width
        in_channels = self.in_channels
        total_bc = batch * in_channels
        out = torch.empty((batch, in_channels, height, width), device=x.device, dtype=x.dtype)

        BLOCK_S = 1024
        grid = (256, 1, 1)

        _log1p_glu_kernel[grid](
            x, out, in_channels, spatial, total_bc,
            BLOCK_S=BLOCK_S,
        )
        return out
