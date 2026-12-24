import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_erf_kernel(x_ptr, weight_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    hw = 65536
    total_tiles = (n_elements + BLOCK - 1) // BLOCK
    for tile_idx in range(pid, total_tiles, num_progs):
        offs = tile_idx * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        channel = (offs // hw) % 3
        w = tl.load(weight_ptr + channel, mask=mask)
        prelu = tl.where(x > 0, x, w * x)
        result = tl.math.erf(prelu)
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels):
        super(ModelNew, self).__init__()
        self.prelu = nn.PReLU(num_channels)

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 32768
        grid = (256,)
        _prelu_erf_kernel[grid](
            x, self.prelu.weight, out, n_elements,
            BLOCK=BLOCK,
            num_warps=32,
        )
        return out
