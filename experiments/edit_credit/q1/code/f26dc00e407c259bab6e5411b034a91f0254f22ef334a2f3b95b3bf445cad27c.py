import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_where_kernel(
    x_ptr,
    out_ptr,
    temperature,
    threshold,
    N,
    BLOCK: tl.constexpr,
):
    LOG2E: tl.constexpr = 1.4426950408889634
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    x = x / temperature
    x = x - tl.max(x, axis=0)
    exp = tl.math.exp2(x * LOG2E)
    sum_exp = tl.sum(exp, axis=0)
    sm = exp / sum_exp
    out = tl.where(sm > threshold, sm, 0.0)
    tl.store(out_ptr + row * N + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, threshold, temperature):
        super(ModelNew, self).__init__()
        self.softmax = nn.Softmax(dim=1)
        self.temperature = temperature
        self.threshold = threshold

    def forward(self, x):
        out = torch.empty_like(x)
        M, N = x.shape
        BLOCK = triton.next_power_of_2(N)
        _softmax_where_kernel[(M,)](
            x,
            out,
            self.temperature,
            self.threshold,
            N,
            BLOCK=BLOCK,
        )
        return out
