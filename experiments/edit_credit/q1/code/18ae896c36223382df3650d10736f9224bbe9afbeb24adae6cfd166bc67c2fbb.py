import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_histc_kernel(X, Y, N, bins, lo, scale, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    y = tl.maximum(x, 0.0)
    # replicate torch.histc bin assignment
    scaled = (y - lo) * scale
    idx = tl.where(scaled < 1.0, 0, scaled.to(tl.int32))
    idx = tl.where(idx >= bins, bins - 1, idx)
    tl.atomic_add(Y + idx, 1, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, bins, min_bin, max_bin):
        super().__init__()
        self.input_shape = input_shape
        self.bins = bins
        self.min_bin = min_bin
        self.max_bin = max_bin

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        y = torch.zeros(self.bins, dtype=torch.int64, device=x.device)
        scale = self.bins / (self.max_bin - self.min_bin)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _max_histc_kernel[grid](x, y, N, self.bins, self.min_bin, scale,
                                BLOCK_SIZE=BLOCK_SIZE)
        return y


def get_inputs():
    x = torch.randn(768, 768)
    return [x]


def get_init_inputs():
    return [(768, 768), 100, -10.0, 10.0]
