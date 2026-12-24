import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_normalize_kernel(X, Y, alpha, ROW_ELEMS: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, ROW_ELEMS)
    base = row * ROW_ELEMS
    a = tl.load(alpha)

    x = tl.load(X + base + offs)
    # PReLU: relu(x) + alpha * min(0, x)
    p = tl.maximum(x, 0.0) + a * tl.minimum(x, 0.0)

    ss = tl.sum(p * p, axis=0)
    norm = tl.sqrt(ss)
    tl.store(Y + base + offs, p / norm)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)

    def forward(self, x):
        alpha = self.prelu.weight
        N, C, H, W = x.shape
        row_elems = C * H * W
        out = torch.empty_like(x)
        _prelu_normalize_kernel[(N,)](x, out, alpha, row_elems)
        return out
