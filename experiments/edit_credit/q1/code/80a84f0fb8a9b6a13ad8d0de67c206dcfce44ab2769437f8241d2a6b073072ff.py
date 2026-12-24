import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_lt_kernel(X, Out, N, threshold, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    e = e / tl.sum(e, axis=0)
    result = (e < threshold).to(tl.int8)
    tl.store(Out + row * N + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, threshold):
        super().__init__()
        self.input_size = input_size
        self.threshold = threshold

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=torch.int8, device=x.device)
        n = x.shape[1]
        block_n = triton.next_power_of_2(n)
        _softmax_lt_kernel[(x.shape[0],)](
            x, out, n, self.threshold, BLOCK_N=block_n,
        )
        return out
