import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sub_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    out_base = OUT + row * N

    m = -float("inf")
    for off in range(0, N, BLOCK_SIZE):
        idx = off + tl.arange(0, BLOCK_SIZE)
        mask = idx < N
        x = tl.load(base + idx, mask=mask, other=-float("inf"))
        m = tl.maximum(m, tl.max(x, 0))

    denom = 0.0
    for off in range(0, N, BLOCK_SIZE):
        idx = off + tl.arange(0, BLOCK_SIZE)
        mask = idx < N
        x = tl.load(base + idx, mask=mask, other=-float("inf"))
        denom += tl.sum(tl.exp(x - m), 0)

    inv = 1.0 / denom
    for off in range(0, N, BLOCK_SIZE):
        idx = off + tl.arange(0, BLOCK_SIZE)
        mask = idx < N
        x = tl.load(base + idx, mask=mask, other=-float("inf"))
        y = tl.exp(x - m) * inv - 0.5
        tl.store(out_base + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.input_size = input_size
        self.num_classes = num_classes

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[1]
        BLOCK_SIZE = triton.next_power_of_2(N)
        grid = (x.shape[0],)
        _softmax_sub_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
