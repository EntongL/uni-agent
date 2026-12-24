import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_lt_kernel(X, Out, N, threshold, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    x = tl.load(X + row * N + cols)
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    denom = tl.sum(e, axis=0)
    s = e / denom
    result = s < threshold
    tl.store(Out + row * N + cols, result.to(tl.int8))


class ModelNew(nn.Module):
    def __init__(self, input_size, threshold):
        super().__init__()
        self.input_size = input_size
        self.threshold = threshold

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=torch.int8, device=x.device)
        batch_size = x.shape[0]
        n = self.input_size
        BLOCK_N = triton.next_power_of_2(n)
        _softmax_lt_kernel[(batch_size,)](
            x, out, n, self.threshold, BLOCK_N=BLOCK_N
        )
        return out
