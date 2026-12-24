import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardsigmoid_mean_kernel(X, Out,
                             C, HW,
                             BLOCK_HW: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)

    base = X + (b * C + c) * HW
    offs = tl.arange(0, BLOCK_HW)
    mask = offs < HW
    x = tl.load(base + offs, mask=mask, other=0.0)

    # F.hardsigmoid: clamp((x + 3) / 6, 0, 1)
    x = tl.maximum(tl.minimum((x + 3.0) / 6.0, 1.0), 0.0)

    s = tl.sum(x, axis=0)
    out = s / HW
    tl.store(Out + b * C + c, out)


def _grid(meta):
    return (meta['B'], meta['C'])


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty((B, C), device=x.device, dtype=x.dtype)

        BLOCK_HW = triton.next_power_of_2(HW)
        _hardsigmoid_mean_kernel[(B, C)](
            x, out,
            C, HW,
            BLOCK_HW=BLOCK_HW,
        )
        return out
