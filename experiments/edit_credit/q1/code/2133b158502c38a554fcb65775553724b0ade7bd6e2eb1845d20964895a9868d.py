import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_round_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.math.tanh(x)
    # round to nearest even (matches torch.round)
    fy = tl.math.floor(y)
    frac = y - fy
    # when frac == 0.5, round to even integer; otherwise standard round
    rounded = tl.where(
        frac > 0.5,
        fy + 1.0,
        tl.where(
            frac < 0.5,
            fy,
            tl.where((fy.to(tl.int32) % 2) == 0, fy, fy + 1.0),
        ),
    )
    tl.store(out_ptr + offs, rounded, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = ((n_elements + BLOCK - 1) // BLOCK,)
        _tanh_round_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
