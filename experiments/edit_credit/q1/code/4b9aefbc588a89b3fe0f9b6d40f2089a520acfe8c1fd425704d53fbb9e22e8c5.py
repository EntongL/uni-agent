import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _histc_kernel(X, Out, numel, N_BINS, MIN_VAL, MAX_VAL, BLOCK_SIZE: tl.constexpr):
    # One program per tile of the flattened input. Each element y = maximum(x, 0)
    # is mapped to a bin exactly like torch.histc:
    #   idx = floor((y - min) / (max - min) * bins), clamped into [0, bins-1].
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(X + offs, mask=mask, other=0.0)
    x = tl.maximum(x, 0.0)  # y = maximum(x, 0)
    scale = N_BINS / (MAX_VAL - MIN_VAL)
    b = ((x - MIN_VAL) * scale).to(tl.int32)  # float->int32 truncates == floor for x>=min
    b = tl.where(mask, b, 0)
    b = tl.minimum(tl.maximum(b, 0), N_BINS - 1)
    tl.atomic_add(Out + b, 1)


class ModelNew(nn.Module):
    def __init__(self, input_shape, bins, min_bin, max_bin):
        super().__init__()
        self.input_shape = input_shape
        self.bins = bins
        self.min_bin = min_bin
        self.max_bin = max_bin

    def forward(self, x):
        numel = x.numel()
        hist = torch.zeros(self.bins, dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _histc_kernel[grid](
            x, hist, numel, self.bins, self.min_bin, self.max_bin,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return hist
