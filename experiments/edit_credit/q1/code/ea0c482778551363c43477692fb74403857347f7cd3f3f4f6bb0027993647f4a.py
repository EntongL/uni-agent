import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_count_nonzero_kernel(X, OUT,
                               M, N,
                               BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
    for start in range(0, N, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(base + offs, mask=mask, other=0.0)
        t = tl.math.tanh(x)
        nz = (t != 0.0).to(tl.int32)
        acc += tl.where(mask, nz, 0)
    total = tl.sum(acc)
    tl.store(OUT + row, total.to(tl.int64))


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M,), dtype=torch.int64, device=x.device)
        BLOCK_SIZE = 128
        _tanh_count_nonzero_kernel[(M,)](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
