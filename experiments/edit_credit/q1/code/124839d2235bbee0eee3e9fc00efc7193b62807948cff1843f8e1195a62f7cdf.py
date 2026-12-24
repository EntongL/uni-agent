import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_where_kernel(
    X, OUT,
    threshold, temperature,
    M, N,
    BLOCK_N: tl.constexpr,
):
    # One program per row. Row length N is fixed and small; load whole row.
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    x = tl.load(X + row * N + cols, mask=mask, other=0.0).to(tl.float32)
    x = x / temperature

    # softmax along the row (dim=1)
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    # zero out masked lanes before summing
    exp = tl.where(mask, exp, 0.0)
    denom = tl.sum(exp, axis=0)
    y = exp / denom

    y = tl.where(y > threshold, y, 0.0)
    tl.store(OUT + row * N + cols, y.to(OUT.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, threshold, temperature):
        super(ModelNew, self).__init__()
        self.input_features = input_features
        self.threshold = threshold
        self.temperature = temperature

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        M, N = x.shape
        BLOCK_N = triton.next_power_of_2(N)
        grid = (M,)
        _softmax_where_kernel[grid](
            x, out,
            self.threshold, self.temperature,
            M, N,
            BLOCK_N=BLOCK_N,
        )
        return out
