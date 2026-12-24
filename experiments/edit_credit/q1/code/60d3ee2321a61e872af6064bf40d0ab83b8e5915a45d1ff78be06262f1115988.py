import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardsigmoid_mean_kernel(x_ptr, out_ptr, hw, num_c):
    b = tl.program_id(0)
    c = tl.program_id(1)
    # sum over hw elements for this (b, c)
    total = tl.zeros((), dtype=tl.float32)
    offset = 0
    while offset < hw:
        idx = offset + tl.arange(0, 256)
        mask = idx < hw
        vals = tl.load(x_ptr + (b * num_c + c) * hw + idx, mask=mask, other=0.0)
        # hardsigmoid: clamp(x/6 + 0.5, 0, 1)
        hs = tl.minimum(tl.maximum(vals * (1.0 / 6.0) + 0.5, 0.0), 1.0)
        total += tl.sum(hs)
        offset += 256
    result = total / hw
    tl.store(out_ptr + b * num_c + c, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch_size, channels, height, width = x.shape
        out = torch.empty((batch_size, channels), device=x.device, dtype=torch.float32)
        hw = height * width
        _hardsigmoid_mean_kernel[(batch_size, channels)](
            x, out, hw, channels,
        )
        return out
