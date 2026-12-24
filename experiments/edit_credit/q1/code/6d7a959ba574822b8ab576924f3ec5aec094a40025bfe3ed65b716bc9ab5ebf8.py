import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_lt_kernel(X, Out, N, threshold, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    x = tl.load(X + row * N + cols)
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    s = tl.sum(e, axis=0)
    # p < threshold  <=>  e < threshold * s   (avoids the e/s division)
    out = e < threshold * s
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
