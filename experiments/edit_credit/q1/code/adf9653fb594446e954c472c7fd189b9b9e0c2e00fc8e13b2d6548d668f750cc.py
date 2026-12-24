import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _any_cos_kernel(X, Out,
                    N,
                    BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)

    # any(x, dim=1): OR-reduce over N via max of nonzero indicator
    any_val = 0
    for start in range(0, N, BLOCK_N):
        mask = (start + offs) < N
        v = tl.load(X + row * N + start + offs, mask=mask, other=0.0)
        any_val = tl.max(tl.where(mask, (v != 0).to(tl.int32), 0))

    # cos(any_val) in fp32
    out = tl.cos(any_val.to(tl.float32))

    tl.store(Out + row, out)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        out = torch.empty((B,), device=x.device, dtype=torch.float32)
        BLOCK_N = 1024
        if N > BLOCK_N:
            BLOCK_N = triton.next_power_of_2(N)
        _any_cos_kernel[(B,)](x, out, N, BLOCK_N=BLOCK_N)
        return out
