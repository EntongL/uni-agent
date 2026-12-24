import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sub_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    # find max for numerical stability
    m = tl.full([1], float('-inf'), dtype=tl.float32)
    for start in range(0, N, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        mask = cols < N
        vals = tl.load(base + cols, mask=mask, other=float('-inf'))
        m = tl.maximum(m, tl.max(vals))
    # compute exp and sum
    total = tl.zeros([1], dtype=tl.float32)
    for start in range(0, N, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        mask = cols < N
        vals = tl.load(base + cols, mask=mask, other=float('-inf'))
        e = tl.exp(vals - m)
        e = tl.where(mask, e, 0.0)
        total += tl.sum(e)
    inv = 1.0 / total
    for start in range(0, N, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        mask = cols < N
        vals = tl.load(base + cols, mask=mask, other=float('-inf'))
        e = tl.exp(vals - m) * inv - 0.5
        tl.store(out_ptr + row * N + cols, e, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.input_size = input_size
        self.num_classes = num_classes

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.shape[1]
        BLOCK_N = 1024
        grid = (x.shape[0],)
        _softmax_sub_kernel[grid](x, out, N, BLOCK_N=BLOCK_N)
        return out
