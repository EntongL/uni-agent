import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _prelu_normalize_kernel(X, Y, alpha, N, HW, C, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    row_start = row * C * HW
    hw_start = row_start + tl.arange(0, C * HW)
    hw_mask = tl.arange(0, C * HW) < C * HW

    x = tl.load(X + hw_start, mask=hw_mask, other=0.0)
    a = tl.load(alpha)
    # PReLU: relu(x) + alpha * min(0, x)
    prelu = tl.maximum(x, 0.0) + a * tl.minimum(x, 0.0)

    ss = tl.sum(prelu * prelu, axis=0)
    norm = tl.sqrt(ss)
    y = prelu / norm
    tl.store(Y + hw_start, y, mask=hw_mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)

    def forward(self, x):
        alpha = self.prelu.weight
        C, HW = x.shape[1], x.shape[2] * x.shape[3]
        N = x.shape[0]
        out = torch.empty_like(x)
        _prelu_normalize_kernel[(N,)](x, out, alpha, N, HW, C, BLOCK_SIZE=32)
        return out
