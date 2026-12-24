import torch
import torch.nn as nn
import triton
import triton.language as tl
import triton.language.math as tl_math

_LOG2E: tl.constexpr = 1.4426950408889634


@triton.jit
def _softmax_lt_kernel(X, Out, N, threshold, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    x = tl.load(X + row * N + cols)
    x = x - tl.max(x, axis=0)
    # softmax via base-2 exponential: exp(z) = exp2(z * log2(e))
    e = tl.exp2(x * _LOG2E)
    s = tl.sum(e, axis=0)
    p = e / s
    out = p < threshold
    tl.store(Out + row * N + cols, out)


class ModelNew(nn.Module):
    def __init__(self, input_size, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        rows, cols = x.shape
        BLOCK = triton.next_power_of_2(cols)
        _softmax_lt_kernel[(rows,)](
            x, out, cols, self.threshold, BLOCK=BLOCK
        )
        return out
