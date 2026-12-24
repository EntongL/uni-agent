import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _expm1_prelu_kernel(X, W, Out, NCOLS, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    x = tl.load(X + row * NCOLS + cols)
    w = tl.load(W + cols)
    result = (tl.exp(x) - 1.0) * w
    tl.store(Out + row * NCOLS + cols, result)


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.prelu = nn.PReLU(num_features)

    def forward(self, x):
        out = torch.empty_like(x)
        num_rows = x.shape[0]
        num_cols = x.shape[1]
        BLOCK = triton.next_power_of_2(num_cols)
        w = self.prelu.weight.to(x.device)
        _expm1_prelu_kernel[(num_rows,)](x, w, out, num_cols, BLOCK=BLOCK)
        return out
