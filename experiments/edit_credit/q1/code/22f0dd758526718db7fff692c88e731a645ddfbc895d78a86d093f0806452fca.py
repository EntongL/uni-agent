import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _hardsigmoid_mean_kernel(x_ptr, out_ptr, HW, NUM_C, TILE_HW: tl.constexpr):
    # pid0 -> (b * C + c) row index, pid1 -> HW chunk
    row = tl.program_id(0)
    chunk = tl.program_id(1)

    base = x_ptr + row * HW
    offs = chunk * TILE_HW + tl.arange(0, TILE_HW)
    mask = offs < HW
    x = tl.load(base + offs, mask=mask, other=0.0)

    # NPU F.hardsigmoid(x) == clamp((x + 3) / 6, 0, 1)
    y = (x + 3.0) / 6.0
    y = tl.maximum(0.0, y)
    y = tl.minimum(1.0, y)

    s = tl.sum(y, axis=0)
    tl.atomic_add(out_ptr + row, s)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        ROWS = B * C
        out = torch.zeros((B, C), dtype=x.dtype, device=x.device)

        TILE_HW = triton.next_power_of_2(HW)
        # number of HW chunks per row (keep chunk count modest)
        num_chunks = max(1, HW // TILE_HW)
        num_chunks = min(num_chunks, 8)
        tile = triton.next_power_of_2(triton.cdiv(HW, num_chunks))

        _hardsigmoid_mean_kernel[(ROWS, num_chunks)](x, out, HW, C, TILE_HW=tile)

        out = out / HW
        return out
