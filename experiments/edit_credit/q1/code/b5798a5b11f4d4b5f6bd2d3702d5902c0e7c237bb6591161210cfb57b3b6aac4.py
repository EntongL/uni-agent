import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardsigmoid_mean_kernel(x_ptr, out_ptr, hw, batch_size, BLOCK: tl.constexpr):
    # Each program handles one (batch, channel) output element.
    # out index = b * channels + c ; we linearize over batch*channels programs.
    idx = tl.program_id(0)
    # x layout: (batch, channels, height, width) contiguous
    # element offset for (b, c) is idx * hw
    base = idx * hw
    # load all hw elements, apply hardsigmoid, sum
    total = tl.zeros((), dtype=tl.float32)
    offs = tl.arange(0, BLOCK)
    mask = offs < hw
    # loop over hw in BLOCK chunks
    for start in range(0, hw, BLOCK):
        vals = tl.load(x_ptr + base + start + offs, mask=mask, other=0.0)
        # hardsigmoid: clamp(x/6 + 0.5, 0, 1)
        hs = tl.minimum(tl.maximum(vals * (1.0 / 6.0) + 0.5, 0.0), 1.0)
        total += tl.sum(hs)
    result = total / hw
    tl.store(out_ptr + idx, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        channels = x.shape[1]
        hw = x.shape[2] * x.shape[3]
        out = torch.empty((batch_size, channels), device=x.device, dtype=torch.float32)
        total_programs = batch_size * channels
        _hardsigmoid_mean_kernel[(total_programs,)](
            x, out, hw, batch_size, BLOCK=1024,
        )
        return out
