import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_where_kernel(
    X, Out,
    n_cols,
    temperature,
    threshold,
    BLOCK: tl.constexpr,
):
    # Each program handles one row.
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols
    x = tl.load(X + row * n_cols + offs, mask=mask, other=float("-inf"))
    x = x / temperature
    # Numerically stable softmax.
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    exp = tl.where(mask, exp, 0.0)
    total = tl.sum(exp, axis=0)
    probs = exp / total
    out = tl.where(probs > threshold, probs, 0.0)
    tl.store(Out + row * n_cols + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, threshold, temperature):
        super(ModelNew, self).__init__()
        self.input_features = input_features
        self.threshold = threshold
        self.temperature = temperature

    def forward(self, x):
        out = torch.empty_like(x)
        n_rows, n_cols = x.shape
        BLOCK = triton.next_power_of_2(n_cols)
        _softmax_where_kernel[(n_rows,)](
            x, out,
            n_cols,
            self.temperature,
            self.threshold,
            BLOCK=BLOCK,
        )
        return out
