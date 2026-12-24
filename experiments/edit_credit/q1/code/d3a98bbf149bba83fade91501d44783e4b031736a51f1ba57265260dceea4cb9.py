import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_glu_kernel(x_ptr, out_ptr, in_channels, spatial, total_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    for offset in range(pid * BLOCK, total_elements, num_programs * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < total_elements

        bc = idx // spatial
        s = idx % spatial
        first_idx = bc * 2 * spatial + s
        second_idx = (bc + in_channels) * spatial + s

        a = tl.load(x_ptr + first_idx, mask=mask, other=0.0)
        b_val = tl.load(x_ptr + second_idx, mask=mask, other=0.0)

        a = tl.log(1.0 + a)
        b_val = tl.log(1.0 + b_val)

        result = a * tl.sigmoid(b_val)
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.in_channels = in_channels

    def forward(self, x):
        x = x.contiguous()
        batch, channels, height, width = x.shape
        spatial = height * width
        in_channels = self.in_channels
        total_elements = batch * in_channels * spatial
        out = torch.empty((batch, in_channels, height, width), device=x.device, dtype=x.dtype)

        BLOCK = 1024
        grid = (256, 1, 1)

        _log1p_glu_kernel[grid](
            x, out, in_channels, spatial, total_elements,
            BLOCK=BLOCK,
        )
        return out
